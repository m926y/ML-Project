"""Train-only deterministic CAN regression with fold-local scaling."""
import csv
import argparse
import time
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from check_study import read, verify
from mlp_study import data
from preprocess import FLAGS
from vision_validate import ROOT, evaluate, snapshot, sha


def matrix(model, df):
    x = df[model["cols"]].to_numpy(float)
    z = model["scale"].transform(x)
    mode = model.get("mode","base")
    if mode == "asinh":
        z = np.arcsinh(z)
    elif mode == "clip":
        z = np.clip(z,-2,2)
    elif mode == "tanh":
        z = np.tanh(z)
    elif mode == "unit":
        z[:,model["keep"]] = 0
        z *= np.sqrt(z.shape[1]-len(model["keep"]))/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
    elif mode != "base":
        raise ValueError(mode)
    z[:, model["keep"]] = x[:, model["keep"]]
    if "multipliers" in model:
        z *= model["multipliers"]
    return z


def fit(df, cols, kernel, gamma, alpha, target, mode="base", power=1., softness=.16,
        multipliers=None):
    model = dict(cols=cols, mode=mode, scale=StandardScaler().fit(df[cols].to_numpy(float)),
                 keep=[cols.index(c) for c in FLAGS + ["lane_left_share"]])
    if multipliers is not None:
        model["multipliers"] = multipliers
    x = matrix(model, df)
    y = df.label.eq(2).to_numpy()
    error = df.lka_error_mean.to_numpy()-.25
    if np.ndim(softness):
        error = error[:,None]
    t = y.astype(float) if target == "hard" else expit(error/softness)
    weights = np.where(y, .5/y.mean(), .5/(1-y.mean()))
    if power != 1.:
        weights = weights**power
        weights /= weights.mean()
    model["power"] = power
    center = np.average(t, weights=weights, axis=0)
    model["center"] = center
    model["reg"] = KernelRidge(alpha=alpha, kernel=kernel, gamma=gamma).fit(
        x, t-center, sample_weight=weights)
    return model


def score(model, df):
    return model["center"] + model["reg"].predict(matrix(model, df))


def study(dest, configs, prepare=None):
    dest.mkdir()
    snapshot(dest)
    df, cols = data()
    if sha(ROOT.parent/"direction/train.csv") != "48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed data")
    ref = read(ROOT/"v25/outer.csv")
    additions = {}
    if prepare:
        df, additions = prepare(df,dest)
    rows = [verify(ROOT/"v30/sample",ref).assign(run="mlp")]
    for name, config in configs.items():
        inputs = cols + additions.get(name,[])
        out = dest/name
        out.mkdir()
        with (out/"fits.csv").open("x", newline="") as stream:
            log = csv.writer(stream)
            log.writerow(["run","fold","train","val","kernel","gamma","alpha","target","mode","power","seconds"])

            def predict(tr, va, fold):
                start = time.perf_counter()
                model = fit(df[tr],inputs,*config)
                s = score(model, df[va])
                log.writerow([name,fold,tr.sum(),va.sum(),*config[:4],model["mode"],model["power"],time.perf_counter()-start])
                return s

            with redirect_stdout(StringIO()):
                evaluate(df,predict,out)
        result = verify(out,ref).assign(run=name)
        rows.append(result)
        print(name, result.iloc[1][["recall","fpr","worst","f1"]].to_dict())
    pd.concat(rows).to_csv(dest/"comparison.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scaling",action="store_true")
    group.add_argument("--balance",action="store_true")
    group.add_argument("--gamma",action="store_true")
    args = parser.parse_args()
    configs = {f"{kernel}_{target}_{alpha}": (kernel, gamma, alpha, target)
               for kernel, gamma in [("rbf",.01),("laplacian",.025)]
               for target in ("hard","soft") for alpha in (.1,1,10)}
    if args.scaling:
        configs = {mode: ("rbf",.01,.1,"soft",mode)
                   for mode in ("base","asinh","clip","tanh","unit")}
    if args.balance:
        configs = {f"power_{p}": ("rbf",.01,.1,"soft","base",p) for p in (0,.25,.5,.75,1)}
    if args.gamma:
        configs = {f"gamma_{g}": ("rbf",g,.1,"soft") for g in (.0025,.005,.01,.02,.04)}
    dest = "v39" if args.gamma else "v37" if args.balance else "v36" if args.scaling else "v32"
    with threadpool_limits(1):
        study(ROOT/dest, configs)
