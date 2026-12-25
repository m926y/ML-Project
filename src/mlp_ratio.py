"""Isolate the MLP contribution while preserving v58's kernel proportions."""
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import confidence_model as can
from blend_study import ROOT, assess, data, sha, snapshot, sources, cutoff
from check_study import KEYS, read
from f1_mix import HASHES, prevalence_f1

OUT = ROOT/"v59"
MODEL = can.MODEL.with_name("mlp_ratio.joblib")
RATIOS = {f"mlp{p}":p/100 for p in sorted([*range(0,41,2),19])}


def kernel_part(static,dual):
    return (.45*static+.36*dual)/.81


def predict(model,confidence,ridge,df):
    if model["hashes"]!=[sha(can.MODEL),sha(can.RIDGE_MODEL)]:
        raise ValueError("Changed dependencies")
    k = kernel_part(can.kernel_score(confidence["kernel"],df),
                    can.kernel_score(ridge["kernel"],df))
    w = model["weight"]
    return (1-w)*k+w*can.mlp_score(confidence["mlp"],df)


def calibrate(df,w):
    keys = KEYS[:3]+["session","label"]
    def load(folder):
        frame = read(ROOT/folder/"oof.csv")
        pd.testing.assert_frame_equal(frame[keys],df[keys])
        return frame.score.to_numpy()
    mlp = load("v31/sample")
    original = .6*load("v48")+.4*load("v55")
    np.testing.assert_allclose(original,load("v58"),rtol=0,atol=1e-12)
    z = (1-w)*(original-.19*mlp)/.81+w*mlp
    y = df.label.eq(2).to_numpy()
    cut = cutoff(y,z,.17)
    if not np.isfinite(z).all() or not np.isfinite(cut) or (z[~y]>=cut).mean()>.17:
        raise ValueError("Invalid calibration")
    df[KEYS].assign(score=z,alarm=z>=cut).to_csv(OUT/"oof.csv",index=False)
    return float(cut),float((z[~y]>=cut).mean())


def run():
    df,_ = data()
    if ([sha(can.MODEL),sha(can.RIDGE_MODEL)]!=HASHES or
            sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718"):
        raise ValueError("Changed training inputs")
    neural = sources(df)
    kernel = {}
    for part in neural["ensemble"]:
        idx = df.index if part=="outer" else df.index[df.date.ne(part)]
        def branch(name):
            frame = read(ROOT/"v47"/name/f"kernel_{part}.csv")
            np.testing.assert_array_equal(frame["index"],idx)
            return frame["0.16"].to_numpy()
        kernel[part] = kernel_part(branch("static"),.6*branch("w16")+.4*branch("side"))
        if not np.isfinite(kernel[part]).all():
            raise ValueError(part)
    OUT.mkdir()
    snapshot(OUT)
    assess(df,OUT,neural,dict.fromkeys(RATIOS,kernel),ratios=RATIOS,ratio_budget=17)
    for seed in neural:
        ref = read(ROOT/"v58"/f"ridge40_b17_{seed}.csv")
        pd.testing.assert_frame_equal(read(OUT/f"mlp19_{seed}_17.csv"),ref,atol=1e-12,rtol=0)
    table = read(OUT/"summary.csv")
    table["weight"] = table.name.map(RATIOS)
    table["adjusted_f1"] = [prevalence_f1(r.recall,r.fpr) for r in table.itertuples()]
    ranking = table[table.seed=="ensemble"].sort_values(
        ["adjusted_f1","f1","fpr","weight"],ascending=[False,False,True,True])
    ranking.to_csv(OUT/"ranking.csv",index=False)
    w = float(ranking[ranking.name!="mlp19"].iloc[0].weight)
    cut,fpr = calibrate(df,w)
    model = dict(weight=w,cut=cut,hashes=HASHES,budget=.17)
    with MODEL.open("xb") as f:
        joblib.dump(model,f)
    if joblib.load(MODEL)!=model:
        raise ValueError("Reload mismatch")
    print(w,cut,fpr,sha(MODEL))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
