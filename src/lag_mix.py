"""Current-window lagged lateral demand errors blended with frozen v58 scores."""
import csv
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import trio
import f1_mix
from blend_study import ROOT, assess, data, kernels, sha, snapshot, sources, cutoff
from check_study import KEYS, read
from confidence_study import SETS, factors
from kernel_study import fit, score

OUT = ROOT/"v60"
MODEL = f1_mix.MODEL.with_name("lag_mix.joblib")
BASE = "d1b301936178674bd7498b0b863c2801096a8f0bd6d8bded2a26cfaa4e0910c1"


def features(seq):
    v,d,a = seq[:,0],seq[:,1],seq[:,2]
    target,actual = v*v*d,v*v*a
    result = {}
    for n in (3,6,12):
        lag = np.abs(target[:,:-n]-actual[:,n:]).mean(axis=1)
        sync = np.abs(target[:,n:]-actual[:,n:]).mean(axis=1)
        result[f"lag_mae_{n}"] = lag
        result[f"lag_gain_{n}"] = sync-lag
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Invalid lag inputs")
    return result


def predict(model,df,seq,base):
    if sha(f1_mix.MODEL)!=model["base_hash"]:
        raise ValueError("Changed v58 model")
    w = model["weight"]
    return (1-w)*base+w*score(model["kernel"],df.assign(**features(seq)))


def references(df):
    neural = sources(df)
    plain = {}
    for part in neural["ensemble"]:
        idx = df.index if part=="outer" else df.index[df.date.ne(part)]
        def branch(group):
            frame = read(ROOT/"v47"/group/f"kernel_{part}.csv")
            np.testing.assert_array_equal(frame["index"],idx)
            return frame["0.16"].to_numpy()
        plain[part] = branch("static")
        dual = .6*branch("w16")+.4*branch("side")
        for values in neural.values():
            m = values[part]
            values[part] = .6*(.75*plain[part]+.25*m)+.4*(.9*dual+.1*m)
    return neural,plain


def train():
    df,cols = data()
    if (sha(f1_mix.MODEL)!=BASE or
            sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718"):
        raise ValueError("Changed inputs")
    base,plain = references(df)
    OUT.mkdir()
    snapshot(OUT)
    for row in df.itertuples():
        path = trio.DATA/row.split/row.record/f"can_{row.frame:04d}.csv"
        if sha(path)!=row.can_sha256:
            raise ValueError(path)
    seq = trio.sequences(df)
    extra = features(seq)
    frame = df.assign(**extra)
    cols = cols+list(extra)
    scale = factors(cols,SETS["static"])
    sub = OUT/"kernel"
    sub.mkdir()
    lag = {k:v[:,0] for k,v in kernels(frame,cols,sub,np.array([.16]),scale).items()}
    models,ratios = {"base":plain},{"base":1.}
    for prefix,values in [("plain",plain),("lag",lag)]:
        for pct in (5,10,20,30,40):
            name = f"{prefix}{pct}"
            models[name],ratios[name] = values,1-pct/100
    assess(df,OUT,base,models,ratios=ratios,ratio_budget=17)
    for seed in base:
        pd.testing.assert_frame_equal(read(OUT/f"base_{seed}_17.csv"),
                                      read(ROOT/"v58"/f"ridge40_b17_{seed}.csv"))
    table = read(OUT/"summary.csv")
    ranking = table[table.seed=="ensemble"].copy()
    ranking["weight"] = 1-ranking.name.map(ratios)
    ranking["adjusted"] = [f1_mix.prevalence_f1(r.recall,r.fpr) for r in ranking.itertuples()]
    ranking = ranking.sort_values(["adjusted","f1","weight"],ascending=[False,False,True])
    ranking.to_csv(OUT/"ranking.csv",index=False)
    w = float(ranking[ranking.name.str.startswith("lag")].iloc[0].weight)
    oof = read(ROOT/"v58/oof.csv")
    pd.testing.assert_frame_equal(oof[KEYS],df[KEYS])
    with (OUT/"fits.csv").open("x",newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["fold","n","seconds"])
        def build(rows,name):
            start = time.perf_counter()
            model = fit(rows,cols,"rbf",.01,.1,"soft",multipliers=scale)
            log.writerow([name,len(rows),time.perf_counter()-start])
            return model
        z = np.full(len(df),np.nan)
        for s in sorted(df.session.unique()):
            val = df.session.eq(s)
            z[val] = score(build(frame[~val],s),frame[val])
        z = (1-w)*oof.score.to_numpy()+w*z
        y = df.label.eq(2).to_numpy()
        cut = cutoff(y,z,.17)
        if not np.isfinite(z).all() or not np.isfinite(cut) or (z[~y]>=cut).mean()>.17:
            raise ValueError("Invalid calibration")
        df[KEYS].assign(score=z,alarm=z>=cut).to_csv(OUT/"oof.csv",index=False)
        bundle = dict(kernel=build(frame,"full"),weight=w,cut=float(cut),base_hash=BASE)
    with MODEL.open("xb") as stream:
        joblib.dump(bundle,stream,compress=3)
    np.testing.assert_array_equal(score(bundle["kernel"],frame),score(joblib.load(MODEL)["kernel"],frame))
    print(w,cut,(z[~y]>=cut).mean(),sha(MODEL))


if __name__=="__main__":
    with threadpool_limits(1):
        train()
