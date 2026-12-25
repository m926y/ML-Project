"""Select a frozen two-score blend by Train sensitivity to class prevalence."""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import confidence_model as can
from blend_study import ROOT, data, sha, snapshot, sources, cutoff, thresholds
from check_study import KEYS, read

OUT = ROOT/"v58"
MODEL = can.MODEL.with_name("f1_mix.joblib")
HASHES = ["c650982cbe37ccffc6a93b8d574cf4b4c34d3dfc16783477b1e9a9dbdadbdd30",
          "fcd63c4816e594f47af335df1756c746ae36f70dea6f6aadece4adcbb78729b9"]


def predict(model,confidence,ridge):
    if model["hashes"]!=[sha(can.MODEL),sha(can.RIDGE_MODEL)]:
        raise ValueError("Changed dependencies")
    w = model["ridge_weight"]
    return (1-w)*confidence+w*ridge


def prevalence_f1(tpr,fpr):
    p = np.array([.1,.2,.3])
    return (2*p*tpr/(p*(1+tpr)+(1-p)*fpr)).mean()


def run():
    df,_ = data()
    if ([sha(can.MODEL),sha(can.RIDGE_MODEL)]!=HASHES or
            sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718"):
        raise ValueError("Inputs changed")
    OUT.mkdir()
    snapshot(OUT)
    y = df.label.eq(2).to_numpy()
    days = sorted(df.date.unique())
    neural = sources(df)
    kernels = {}
    for part in [*days,"outer"]:
        idx = df.index if part=="outer" else df.index[df.date.ne(part)]
        def branch(group):
            frame = read(ROOT/"v47"/group/f"kernel_{part}.csv")
            np.testing.assert_array_equal(frame["index"],idx)
            return frame["0.16"].to_numpy()
        kernels[part] = branch("static"),.6*branch("w16")+.4*branch("side")

    rows,cuts = [],[]
    for seed,mlp in neural.items():
        for pct in range(0,101,10):
            w = pct/100
            scores = {k:(1-w)*(.75*a+.25*mlp[k])+w*(.9*b+.1*mlp[k])
                      for k,(a,b) in kernels.items()}
            if not all(np.isfinite(z).all() for z in scores.values()):
                raise ValueError("Nonfinite scores")
            z = scores["outer"]
            ap = average_precision_score(y,z)
            for limit in range(14,21):
                run_id = f"ridge{pct}_b{limit}_{seed}"
                alarms = {p:np.zeros(len(df),bool) for p in ("A","budget")}
                for day in days:
                    m = df.date.eq(day).to_numpy()
                    inner = scores[day]
                    cut = cutoff(y[~m],inner,limit/100)
                    if not np.isfinite(cut) or (inner[~y[~m]]>=cut).mean()>limit/100:
                        raise ValueError(run_id)
                    for policy,c in [("A",thresholds(y[~m],inner)["A"]),("budget",cut)]:
                        cuts.append([run_id,day,policy,c])
                        alarms[policy][m] = z[m]>=c
                frame = df[KEYS].assign(score=z,**alarms)
                if (pct,limit) in [(0,15),(100,20)]:
                    ref = "v47/static" if pct==0 else "v54/side_40"
                    pd.testing.assert_frame_equal(frame,read(ROOT/f"{ref}_{seed}_{limit}.csv"))
                frame.to_csv(OUT/f"{run_id}.csv",index=False)
                for policy,pred in alarms.items():
                    for day in [*days,"all"]:
                        mask = df.date.eq(day).to_numpy() | (day=="all")
                        t,a = y[mask],pred[mask]
                        tp,fp,fn,tn = (t&a).sum(),(~t&a).sum(),(t&~a).sum(),(~t&~a).sum()
                        recall,fpr = tp/(tp+fn),fp/(fp+tn)
                        rows.append([run_id,seed,pct,limit,policy,day,prevalence_f1(recall,fpr),
                                     ap if day=="all" else average_precision_score(t,z[mask]),
                                     tp/max(tp+fp,1),recall,2*tp/(2*tp+fp+fn),fpr,tp,fp,fn,tn])
    table = pd.DataFrame(rows,columns="run seed pct limit policy day adjusted_f1 ap precision recall f1 fpr tp fp fn tn".split())
    table.to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(cuts,columns=["run","day","policy","cut"]).to_csv(OUT/"cuts.csv",index=False)
    budget = table[table.policy=="budget"]
    summary = budget[budget.day=="all"].set_index("run").copy()
    summary["worst"] = budget[budget.day!="all"].groupby("run").recall.min()
    summary.to_csv(OUT/"summary.csv")
    ensemble = summary[summary.seed=="ensemble"].sort_values(
        ["adjusted_f1","f1","fpr","pct"],ascending=[False,False,True,True])
    print(ensemble.head(5).round(5).to_string())
    pick = ensemble[ensemble.pct.between(10,90)].iloc[0]
    w = float(pick.pct)/100
    parts = []
    keys = KEYS[:3]+["session","label"]
    for version in ("v48","v55"):
        oof = read(ROOT/version/"oof.csv")
        pd.testing.assert_frame_equal(oof[keys],df[keys])
        parts.append(oof.score.to_numpy())
    model = dict(ridge_weight=w,hashes=HASHES,limit=int(pick.limit))
    z = predict(model,*parts)
    cut = cutoff(y,z,pick.limit/100)
    if not np.isfinite(cut) or (z[~y]>=cut).mean()>pick.limit/100:
        raise ValueError("Invalid cut")
    model["cut"] = float(cut)
    df[KEYS].assign(score=z,alarm=z>=cut).to_csv(OUT/"oof.csv",index=False)
    with MODEL.open("xb") as stream:
        joblib.dump(model,stream)
    np.testing.assert_array_equal(predict(joblib.load(MODEL),*parts),z)
    print(pick.name,cut,(z[~y]>=cut).mean(),sha(MODEL))


if __name__=="__main__":
    with threadpool_limits(1):
        run()
