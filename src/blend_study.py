"""Matched MLP seeds and fold-local CAN kernel models, using Train only."""
import csv
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from alarm_policy import thresholds
from check_study import KEYS, read, verify
from kernel_budget import cutoff
from kernel_study import ROOT, data, fit, score, sha, snapshot

WIDTHS = np.array([.04,.08,.12,.16,.24,.32,.48])
SEEDS = ("42","43","44","ensemble")


def sources(df):
    paths = [ROOT/"v29"/f"sample_{s}" for s in SEEDS[:-1]]+[ROOT/"v30/sample"]
    result = {}
    for seed,folder in zip(SEEDS,paths):
        verify(folder,df)
        result[seed] = {"outer":read(folder/"outer.csv").score.to_numpy()}
        for day in df.date.unique():
            result[seed][day] = read(folder/f"{day}.csv").score.to_numpy()
    for name in result["ensemble"]:
        np.testing.assert_allclose(result["ensemble"][name],
            np.mean([result[s][name] for s in SEEDS[:-1]],axis=0),atol=1e-12,rtol=0)
    return result


def kernels(df,cols,out,widths,multipliers=None,alpha=.1):
    outer = np.full((len(df),len(widths)),np.nan)
    matrices = {"outer":outer}
    with (out/"fits.csv").open("x",newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["day","fold","train","validation","widths","seconds"])
        def predict(tr,va,fold):
            start = time.perf_counter()
            model = fit(df[tr],cols,"rbf",.01,alpha,"soft",softness=widths,multipliers=multipliers)
            values = score(model,df[va])
            log.writerow([day,fold,tr.sum(),va.sum(),str(widths),time.perf_counter()-start])
            return values
        for day in sorted(df.date.unique()):
            hold = df.date.eq(day).to_numpy()
            inner = np.full_like(outer,np.nan)
            for session in sorted(df.session[~hold].unique()):
                va = df.session.eq(session).to_numpy()
                if (va&hold).any():
                    raise ValueError("Overlapping session")
                inner[va] = predict(~(hold|va),va,session)
            matrices[day] = inner[~hold]
            outer[hold] = predict(~hold,hold,"refit")
    for name,x in matrices.items():
        if not np.isfinite(x).all():
            raise ValueError("Missing kernel scores")
        frame = pd.DataFrame(x,columns=widths)
        frame["index"] = df.index if name=="outer" else df.index[df.date.ne(name)]
        frame.to_csv(out/f"kernel_{name}.csv",index=False)
        if multipliers is None and alpha==.1:
            base = read(ROOT/"v32/rbf_soft_0.1"/f"{name}.csv").score
            np.testing.assert_allclose(x[:,list(widths).index(.16)],base,atol=1e-9,rtol=0)
    return matrices


def assess(df,out,neural,models,ratios=None,limits_by_name=None,ratio_budget=15):
    rows, limits = [], []
    days = sorted(df.date.unique())
    y = df.label.eq(2).to_numpy()
    for name,kernel in models.items():
        for seed,net in neural.items():
            for w,budget in ([(ratios[name],ratio_budget)] if ratios is not None else ((.1,20),(.25,15))):
                limit = (limits_by_name[name] if limits_by_name else budget)/100
                run = f"{name}_{seed}_{budget}"
                s = (1-w)*kernel["outer"]+w*net["outer"]
                alarms = {p:np.zeros(len(y),bool) for p in ("A","budget")}
                for day in days:
                    mask = df.date.eq(day).to_numpy()
                    inner = (1-w)*kernel[day]+w*net[day]
                    cuts = {"A":thresholds(y[~mask],inner)["A"],
                            "budget":cutoff(y[~mask],inner,limit)}
                    if (inner[~y[~mask]]>=cuts["budget"]).mean()>limit:
                        raise ValueError("Inner FPR exceeded")
                    for p,cut in cuts.items():
                        limits.append([run,day,p,cut])
                        alarms[p][mask] = s[mask]>=cut
                df[KEYS].assign(score=s,**alarms).to_csv(out/f"{run}.csv",index=False)
                if name=="w16" and seed=="ensemble":
                    ref = read(ROOT/"v35"/f"mix_{round(100*w)}"/"outer.csv")
                    pd.testing.assert_frame_equal(df[KEYS],ref[KEYS])
                    np.testing.assert_array_equal(alarms["budget"],ref[f"alarm_{budget}"])
                for p,pred in alarms.items():
                    for day in days+["all"]:
                        mask = df.date.eq(day).to_numpy() | (day=="all")
                        t,z = y[mask],pred[mask]
                        tp,fp,fn = (t&z).sum(),(~t&z).sum(),(t&~z).sum()
                        rows.append([name,seed,budget,p,day,t.sum(),average_precision_score(t,s[mask]),
                                     tp/max(z.sum(),1),tp/t.sum(),fp/(~t).sum(),2*tp/(z.sum()+t.sum()),fp,fn])
    pd.DataFrame(limits,columns=["run","day","policy","cut"]).to_csv(out/"cuts.csv",index=False)
    table = pd.DataFrame(rows,columns="name seed budget policy day pos ap precision recall fpr f1 fp fn".split())
    table.to_csv(out/"metrics.csv",index=False)
    sub = table.query("policy=='budget'")
    keys = ["name","seed","budget"]
    totals = sub[sub.day=="all"].set_index(keys).drop(columns=["day","policy","pos"])
    daily = sub[sub.day!="all"].groupby(keys)
    totals["worst"] = daily.recall.min()
    totals["peak"] = daily.fpr.max()
    totals.to_csv(out/"summary.csv")
    print(totals.xs("ensemble",level="seed").round(4).to_string())


if __name__=="__main__":
    out = ROOT/"v45"
    out.mkdir()
    snapshot(out)
    with threadpool_limits(1):
        df,cols = data()
        if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
            raise ValueError("Unexpected training features")
        neural = sources(df)
        scores = kernels(df,cols,out,WIDTHS)
        assess(df,out,neural,{f"w{round(100*w)}":{k:v[:,i] for k,v in scores.items()}
                              for i,w in enumerate(WIDTHS)})
