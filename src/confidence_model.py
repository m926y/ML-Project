"""Train and score single or dual kernel ridge models blended with an MLP."""
import argparse
import csv
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from check_study import ROOT, KEYS, read
from confidence_study import SETS, factors
from kernel_budget import cutoff
from kernel_study import data, fit, score, sha, snapshot
from train_budget import predict as mlp_score

OUT = ROOT/"v48"
MODEL = ROOT.parents[1]/"models"/"candidates"/"confidence_mix.joblib"
GRID_MODEL = MODEL.with_name("confidence_grid.joblib")
RIDGE_MODEL = MODEL.with_name("ridge_mix.joblib")
KEY = KEYS[:3]


def verify(df,folder,name,kernel_dir,limit,w=.25):
    # Independently choose the highest feasible threshold maximizing true positives.
    budget = 20 if limit==20 else 15
    holdout = read(folder/f"{name}_ensemble_{budget}.csv")
    pd.testing.assert_frame_equal(df[KEYS],holdout[KEYS])
    for day in sorted(df.date.unique()):
        mask = df.date.eq(day)
        for split in (day,"outer"):
            k = read(kernel_dir/f"kernel_{split}.csv")
            m = read(ROOT/"v30/sample"/f"{split}.csv")
            if split == day:
                for part in (k,m):
                    np.testing.assert_array_equal(part["index"],df.index[~mask])
            else:
                pd.testing.assert_frame_equal(m[KEYS],df[KEYS])
                np.testing.assert_array_equal(k["index"],df.index)
            z = k["0.16"].to_numpy()
            if budget==20:
                base = read(ROOT/"v47/w16"/f"kernel_{split}.csv")
                np.testing.assert_array_equal(base["index"],k["index"])
                z = .6*base["0.16"].to_numpy()+.4*z
            z = (1-w)*z+w*m.score.to_numpy()
            if split == day:
                labels = df.label[~mask].eq(2).to_numpy()
                neg = np.sort(z[~labels])
                pos = np.sort(z[labels])
                cuts = np.r_[np.inf,np.unique(z)[::-1]]
                ok = (len(neg)-np.searchsorted(neg,cuts))*100 <= limit*len(neg)
                best = cuts[ok][np.argmax(len(pos)-np.searchsorted(pos,cuts[ok]))]
            else:
                np.testing.assert_allclose(z,holdout.score,rtol=0,atol=1e-12)
                np.testing.assert_array_equal(z[mask]>=best,holdout.budget[mask])
    screen = read(folder/"screen.csv")
    passed = screen[(screen.name==name) & (screen.budget==15)]
    if budget==20:
        from ridge_study import choose
        valid = choose(screen)["name"]==name
    elif name=="static":
        valid = len(passed)==2 and passed.paired_pass.all()
    else:
        # Select a comparison model only. This does not promote the primary model.
        candidates = screen[screen.ensemble & (screen.peak<=.2) & (screen.fpr<=.15)]
        best = candidates.sort_values(["worst","recall","f1"],ascending=False).iloc[0]
        valid = best["name"]==name and name.endswith(f"_b{limit}")
    if not valid:
        raise ValueError("Validation did not pass")


def kernel_score(kernel,df):
    z = score(kernel,df)
    if "base_kernel" in kernel:
        w = kernel["side_weight"]
        z = (1-w)*score(kernel["base_kernel"],df)+w*z
    return z


def predict(model,df):
    if df.empty or not np.isfinite(df[model["kernel"]["cols"]]).all().all():
        raise ValueError("Need 48 finite inputs")
    w = model["mlp_weight"]
    z = (1-w)*kernel_score(model["kernel"],df)+w*mlp_score(model["mlp"],df)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite score")
    return z


def train(grid=False,ridge=False):
    alpha,w = .1,.25
    if ridge:
        folder,name = ROOT/"v54","side_40"
        kernel_dir,limit,w = ROOT/"v47/side",20,.1
        path,out = RIDGE_MODEL,ROOT/"v55"
        def scale(cols):
            return factors(cols,SETS["side"])
    elif grid:
        from confidence_grid import OUT as cache, weights as grid_weights
        folder,name,limit = ROOT/"v51","s250_t100_b14",14
        kernel_name = name.split("_b")[0]
        kernel_dir = cache/kernel_name
        def scale(cols):
            return grid_weights(cols,kernel_name)
        path,out = GRID_MODEL, ROOT/"v52"
    else:
        folder,name,limit = ROOT/"v47","static",15
        kernel_dir = folder/name
        def scale(cols):
            return factors(cols,SETS[name])
        path,out = MODEL,OUT
    if path.exists():
        raise FileExistsError(path)
    df,cols = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Training features changed")
    verify(df,folder,name,kernel_dir,limit,w)
    mlp = path.parent.parent/"budget_sample.joblib"
    if sha(mlp)!="9776062e884aa73f63f5f026fb2a3773eea05a8c0ce14645ecd0cfa4b3a1e66b":
        raise ValueError("MLP mismatch")
    source = ROOT/"v31/sample/oof.csv"
    oof = read(source)
    keys = KEY+["session","label"]
    pd.testing.assert_frame_equal(oof[keys],df[keys])
    out.mkdir()
    snapshot(out)
    weights = scale(cols)
    with (out/"fits.csv").open("x",newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["session","n","seconds"])

        def build(train,name):
            start = time.perf_counter()
            model = fit(train,cols,"rbf",.01,alpha,"soft",multipliers=weights)
            log.writerow([name,len(train),time.perf_counter()-start])
            if ridge:
                start = time.perf_counter()
                model["base_kernel"] = fit(train,cols,"rbf",.01,alpha,"soft")
                model["side_weight"] = .4
                log.writerow([f"{name}_base",len(train),time.perf_counter()-start])
            return model

        z = np.full(len(df),np.nan)
        for session in sorted(df.session.unique()):
            m = df.session.eq(session)
            z[m] = (1-w)*kernel_score(build(df[~m],session),df[m])+w*oof.score[m]
        y = df.label.eq(2).to_numpy()
        cut = cutoff(y,z,limit/100)
        if not np.isfinite(cut) or (z[~y]>=cut).mean()>limit/100:
            raise ValueError("Invalid cut")
        df[keys].assign(score=z,alarm=z>=cut).to_csv(out/"oof.csv",index=False)
        bundle = dict(kernel=build(df,"full"),mlp=joblib.load(mlp),mlp_weight=w,
                      budget=limit/100,cut=cut,softness=.16,configuration=name, distance_weights=dict(zip(cols,weights**2)),
                      environment=(out/"environment.txt").read_text(),oof_hash=sha(source))
    if not grid and not ridge:
        bundle["boosted"] = sorted(SETS["static"])
    expected = predict(bundle,df)
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        joblib.dump(bundle,f,compress=3)
    np.testing.assert_array_equal(expected,predict(joblib.load(path),df))
    df[KEY].assign(score=expected,alarm=expected>=cut).to_csv(out/"check.csv",index=False)
    print("Threshold",cut,"OOF FPR",(z[~y]>=cut).mean(),"SHA256",sha(path))


def apply(table,output,grid=False,ridge=False):
    model = joblib.load(RIDGE_MODEL if ridge else GRID_MODEL if grid else MODEL)
    cols = model["kernel"]["cols"]
    frame = pd.read_csv(table,usecols=lambda c:c in KEY+cols)
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate frame keys")
    z = predict(model,frame)
    frame[KEY].assign(score=z,alarm=z>=model["cut"]).to_csv(output,index=False,mode="x")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--grid",action="store_true")
    variant.add_argument("--ridge",action="store_true")
    modes = parser.add_subparsers(dest="mode",required=True)
    modes.add_parser("train")
    p = modes.add_parser("predict")
    p.add_argument("table",type=Path)
    p.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.mode=="train":
            train(args.grid,args.ridge)
        else:
            apply(args.table,args.output,args.grid,args.ridge)
