"""Perspective-normalized local road appearance with matched RGB controls."""
import csv
import time

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.special import expit
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits

import f1_mix
import road_model
from lag_mix import BASE, references
from blend_study import ROOT, assess, data, sha, snapshot, cutoff
from check_study import KEYS, read
from vision_audit import KEY, image_path

OUT = ROOT/"v61"
MODEL = f1_mix.MODEL.with_name("road_texture.joblib")
# Widen the field of view toward the bottom, sampling more densely in the distance.
depth = np.linspace(0,1,96)[:,None]**1.5
Y,X = np.broadcast_arrays(.535+.41*depth,
                          .5+(.115+.38*depth)*np.linspace(-1,1,160))


def describe(gray):
    h,w = gray.shape
    road = map_coordinates(gray,[(h-1)*Y,(w-1)*X],order=1)
    mean = uniform_filter(road,(9,21))
    variance = np.maximum(uniform_filter(road**2,(9,21))-mean**2,0)
    # A floor prevents sensor noise in nearly uniform areas from dominating.
    contrast = np.sqrt(variance+8**2)
    local = np.clip((road-mean)/contrast,-3,3)
    dy,dx = np.gradient(local)
    channels = [abs(dx),abs(dy)]
    for radius in (3,7):
        padded = np.pad(road,((0,0),(radius,radius)),mode="reflect")
        shoulders = np.maximum(padded[:,:-2*radius],padded[:,2*radius:])
        channels.append(np.clip((road-shoulders)/contrast,0,3))
    # Preserve spatial layout and distinguish continuous stripes from isolated peaks.
    blocks = np.stack(channels).reshape(4,6,16,10,16)
    pooled = np.stack([blocks.mean(axis=(2,4)),blocks.max(axis=4).mean(axis=2)])
    pooled = np.sqrt(pooled.reshape(8,60))
    pooled /= np.linalg.norm(pooled,axis=1,keepdims=True)+.1
    return pooled.ravel()/np.sqrt(8)


def extract(df):
    if df.duplicated(KEY).any():
        raise ValueError("Duplicate frame")
    result = []
    for row in df.itertuples():
        path = image_path(row)
        if sha(path)!=row.rgb_sha:
            raise ValueError(path)
        with Image.open(path) as im:
            result.append(describe(np.asarray(im.convert("L"),dtype=float)))
    x = np.stack(result)
    if not np.isfinite(x).all():
        raise ValueError("Invalid descriptor")
    return x


def predict(model,df,base):
    if sha(f1_mix.MODEL)!=model["base_hash"]:
        raise ValueError("Changed base")
    w = model["weight"]
    return (1-w)*base+w*model["head"].predict(extract(df))


def train():
    df,_ = data()
    if (sha(f1_mix.MODEL)!=BASE or
            sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718"):
        raise ValueError("Changed inputs")
    manifest = read(ROOT/"v25/manifest.csv")
    pd.testing.assert_frame_equal(df[KEY+["session","date"]],manifest[KEY+["session","date"]])
    for col in ("record","rgb_sha","can_sha256","session"):
        if manifest.groupby(col)[["session","date"]].nunique().max().max()>1:
            raise ValueError(col)
    base,_ = references(df)
    oof = read(ROOT/"v58/oof.csv")
    pd.testing.assert_frame_equal(df[KEYS],oof[KEYS])
    OUT.mkdir()
    snapshot(OUT)
    y = df.label.eq(2).to_numpy()
    target = expit((df.lka_error_mean.to_numpy()-.25)/.16)
    models,ratios = {},{}
    with (OUT/"fits.csv").open("x",newline="",buffering=1) as stream:
        log = csv.writer(stream)
        log.writerow(["run","fold","train","seconds"])

        def fit(mask,fold):
            start = time.perf_counter()
            head = KernelRidge(alpha=.1,kernel="rbf",gamma=1.).fit(x[mask],target[mask])
            log.writerow([name,fold,mask.sum(),time.perf_counter()-start])
            return head

        def sessions(mask,part):
            z = np.full(len(df),np.nan)
            for s in sorted(df.session[mask].unique()):
                val = df.session.eq(s).to_numpy()
                if (val & ~mask).any():
                    raise ValueError("Session crosses day")
                z[val] = fit(mask & ~val,f"{part}_{s}").predict(x[val])
            return z[mask]

        for name,encoder in [("gradient",road_model.extract),("texture",extract)]:
            x = encoder(manifest)
            scores = {"outer":np.full(len(df),np.nan)}
            for day in sorted(df.date.unique()):
                val = df.date.eq(day).to_numpy()
                scores[day] = sessions(~val,day)
                scores["outer"][val] = fit(~val,day).predict(x[val])
            if not all(np.isfinite(z).all() for z in scores.values()):
                raise ValueError("Incomplete RGB scores")
            for pct in (2,5,10,15,20,100):
                models[f"{name}{pct}"] = scores
                ratios[f"{name}{pct}"] = 1-pct/100
        models["base"],ratios["base"] = scores,1.
        assess(df,OUT,base,models,ratios=ratios,ratio_budget=17)
        for seed in base:
            pd.testing.assert_frame_equal(read(OUT/f"base_{seed}_17.csv"),
                                          read(ROOT/"v58"/f"ridge40_b17_{seed}.csv"))
        np.testing.assert_allclose(models["gradient100"]["outer"],
                                   read(ROOT/"v56/road100_ensemble_20.csv").score,atol=1e-10,rtol=0)
        table = read(OUT/"summary.csv")
        ranking = table[table.seed=="ensemble"].copy()
        ranking["weight"] = 1-ranking.name.map(ratios)
        ranking["adjusted"] = [f1_mix.prevalence_f1(r.recall,r.fpr) for r in ranking.itertuples()]
        ranking = ranking.sort_values(["adjusted","f1","weight"],ascending=[False,False,True])
        ranking.to_csv(OUT/"ranking.csv",index=False)
        pick = ranking[ranking.name.str.startswith("texture") & ranking.weight.lt(1)].iloc[0]
        w = float(pick.weight)
        full = np.ones(len(df),bool)
        rgb = sessions(full,"oof")
        z = (1-w)*oof.score.to_numpy()+w*rgb
        cut = cutoff(y,z,.17)
        if not np.isfinite(z).all() or not np.isfinite(cut) or (z[~y]>=cut).mean()>.17:
            raise ValueError("Invalid calibration")
        df[KEYS].assign(rgb=rgb,score=z,alarm=z>=cut).to_csv(OUT/"oof.csv",index=False)
        bundle = dict(weight=w,cut=float(cut),head=fit(full,"final"),base_hash=BASE)
    with MODEL.open("xb") as stream:
        joblib.dump(bundle,stream,compress=3)
    np.testing.assert_array_equal(bundle["head"].predict(x),joblib.load(MODEL)["head"].predict(x))
    print(pick["name"],cut,(z[~y]>=cut).mean(),sha(MODEL))


if __name__=="__main__":
    with threadpool_limits(1):
        train()
