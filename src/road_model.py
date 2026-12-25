"""Road gradient histograms and CAN scores, grouped by day and session."""
import csv
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.special import expit
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits

import confidence_model as can
from blend_study import ROOT, assess, sources, snapshot, data, sha, cutoff
from check_study import read, KEYS
from vision_audit import image_path, KEY

OUT = ROOT/"v56"
MODEL = can.RIDGE_MODEL.with_name("road_mix.joblib")
WEIGHTS = {f"road{p}":p/100 for p in (0,2,5,10,15,20,100)}


def extract(df):
    vectors = []
    if df.duplicated(KEY).any():
        raise ValueError("Duplicate image keys")
    for row in df.itertuples():
        path = image_path(row)
        if sha(path) != row.rgb_sha:
            raise ValueError(path)
        with Image.open(path) as im:
            road = im.crop((im.width//10, int(.43*im.height), im.width*9//10, im.height))
            gray = np.asarray(road.convert("L").resize((160,96)), dtype=float)
        dy,dx = np.gradient(gray)
        angle = np.arctan2(dy,dx)*9/np.pi % 9
        # Interpolate unsigned gradient votes across adjacent bins in each cell.
        base = np.floor(angle).astype(int)
        frac = angle-base
        cells = np.arange(60).reshape(6,10).repeat(16,0).repeat(16,1)
        mag = np.hypot(dx,dy)
        hist = sum(np.bincount((cells*9+(base+i)%9).ravel(), (mag*w).ravel(),
                               minlength=540) for i,w in enumerate((1-frac,frac)))
        hist = hist.reshape(60,9)
        hist /= np.linalg.norm(hist,axis=1,keepdims=True)+1e-6
        vectors.append(hist.ravel()/np.sqrt(60))
    return np.stack(vectors)


def predict(bundle,dual,df):
    if sha(can.RIDGE_MODEL)!=bundle["can_hash"]:
        raise ValueError("Unexpected CAN dependency")
    w = bundle["weight"]
    return (1-w)*can.predict(dual,df)+w*bundle["head"].predict(extract(df))


def paired(df):
    neural = sources(df)
    for day in neural["ensemble"]:
        idx = df.index if day=="outer" else df.index[df.date.ne(day)]
        def branch(group):
            frame = read(ROOT/"v47"/group/f"kernel_{day}.csv")
            np.testing.assert_array_equal(frame["index"],idx)
            return frame["0.16"].to_numpy()
        dual = .6*branch("w16")+.4*branch("side")
        for scores in neural.values():
            scores[day] = .9*dual+.1*scores[day]
    return neural


def train():
    df,_ = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed training features")
    manifest = read(ROOT/"v25/manifest.csv")
    for col in ("record","rgb_sha","can_sha256","session"):
        if manifest.groupby(col).session.nunique().max()>1 or manifest.groupby(col).date.nunique().max()>1:
            raise ValueError(col)
    oof = read(ROOT/"v55/oof.csv")
    pd.testing.assert_frame_equal(df[KEY+["session","label"]],oof[KEY+["session","label"]])
    dual_hash = sha(can.RIDGE_MODEL)
    if dual_hash!="fcd63c4816e594f47af335df1756c746ae36f70dea6f6aadece4adcbb78729b9":
        raise ValueError("Changed CAN model")
    neural = paired(df)
    OUT.mkdir()
    snapshot(OUT)
    x = extract(manifest)
    target = expit((df.lka_error_mean.to_numpy()-.25)/.16)
    y = df.label.eq(2).to_numpy()
    with (OUT/"fits.csv").open("x",newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["run","fold","train","seconds"])

        def fit(mask,fold):
            start = time.perf_counter()
            head = KernelRidge(alpha=.1,kernel="rbf",gamma=1.).fit(x[mask],target[mask])
            log.writerow(["v56",fold,mask.sum(),time.perf_counter()-start])
            return head

        def sessions(include,name):
            z = np.full(len(df),np.nan)
            for s in sorted(df.session[include].unique()):
                val = df.session.eq(s).to_numpy()
                if (val & ~include).any():
                    raise ValueError("Session split")
                z[val] = fit(include & ~val,f"{name}_{s}").predict(x[val])
            return z[include]

        rgb = {"outer":np.full(len(df),np.nan)}
        for day in sorted(df.date.unique()):
            val = df.date.eq(day).to_numpy()
            rgb[day] = sessions(~val,day)
            rgb["outer"][val] = fit(~val,day).predict(x[val])
        if not all(np.isfinite(z).all() for z in rgb.values()):
            raise ValueError("Incomplete image predictions")
        assess(df,OUT,neural,dict.fromkeys(WEIGHTS,rgb),
               ratios={k:1-w for k,w in WEIGHTS.items()},ratio_budget=20)
        ref = read(ROOT/"v54/side_40_ensemble_20.csv")
        base = read(OUT/"road0_ensemble_20.csv")
        pd.testing.assert_frame_equal(base,ref)
        table = read(OUT/"summary.csv")
        rows = table[(table.seed=="ensemble") & ~table.name.isin(["road0","road100"])].copy()
        rows["excess"] = (rows.fpr-.2).clip(lower=0)
        rows["weight"] = rows.name.map(WEIGHTS)
        pick = rows.sort_values(["excess","recall","worst","f1","weight"],
                                ascending=[True,False,False,False,True]).iloc[0]
        w = pick.weight
        all_rows = np.ones(len(df),bool)
        image = sessions(all_rows,"full")
        z = (1-w)*oof.score.to_numpy()+w*image
        cut = cutoff(y,z,.2)
        if not np.isfinite(z).all() or not np.isfinite(cut) or (z[~y]>=cut).mean()>.2:
            raise ValueError("Invalid OOF")
        df[KEYS].assign(rgb=image,score=z,alarm=z>=cut).to_csv(OUT/"oof.csv",index=False)
        bundle = dict(weight=w,head=fit(all_rows,"final"),cut=cut,can_hash=dual_hash)
    with MODEL.open("xb") as stream:
        joblib.dump(bundle,stream,compress=3)
    dual = joblib.load(can.RIDGE_MODEL)
    check = predict(joblib.load(MODEL),dual,df.assign(rgb_sha=manifest.rgb_sha))
    np.testing.assert_allclose(check,(1-w)*can.predict(dual,df)+w*bundle["head"].predict(x))
    df[KEY].assign(score=check,alarm=check>=cut).to_csv(OUT/"check.csv",index=False)
    print(w,cut,(z[~y]>=cut).mean(),sha(MODEL))


if __name__=="__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        train()
