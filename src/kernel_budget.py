"""Paired evaluation at fixed inner FPR budgets. Never refit on held-out days."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, average_precision_score
from check_study import ROOT, KEYS, read, verify


def cutoff(y, score, limit):
    fp,tp,cuts = roc_curve(y,score,drop_intermediate=False)
    return cuts[np.argmax(np.where(fp<=limit,tp,-1))]


def compare(scaling=False,balance=False,gamma=False,extra=None):
    run = "v39" if gamma else "v37" if balance else "v36" if scaling else None
    dest = extra[0]/"budgets" if extra else ROOT/run/"budgets" if run else ROOT/"v33"
    dest.mkdir()
    ref = read(ROOT/"v25/outer.csv")
    tables, cuts = [], []
    sources = [("sample",ROOT/"v30/sample"),("kernel",ROOT/"v32/rbf_soft_0.1")]
    if extra:
        sources.extend((name,extra[0]/name) for name in extra[1])
    if scaling:
        sources.extend((mode,ROOT/"v36"/mode) for mode in ("base","asinh","clip","tanh","unit"))
    if balance:
        sources.extend((f"power_{p}", ROOT/"v37"/f"power_{p}") for p in (0,.25,.5,.75,1))
    if gamma:
        sources.extend((f"gamma_{g}", ROOT/"v39"/f"gamma_{g}") for g in (.0025,.005,.01,.02,.04))
    for name, folder in sources:
        verify(folder, ref)
        df = read(folder/"outer.csv")
        for limit in (.15,.20):
            p = np.zeros(len(df),bool)
            for day in sorted(df.date.unique()):
                mask = df.date.eq(day)
                inner = read(folder/f"{day}.csv").set_index("index")
                cut = cutoff(df.label[~mask].eq(2),inner.score,limit)
                p[mask] = df.score[mask].ge(cut)
                cuts.append([name,limit,day,cut])
            if limit == .20:
                np.testing.assert_array_equal(p,df.C)
            df[KEYS+["score"]].assign(alarm=p).to_csv(dest/f"{name}_{int(limit*100)}.csv",index=False)
            for day in [*sorted(df.date.unique()),"all"]:
                m = df.date.eq(day) | (day=="all")
                y, pred = df.label[m].eq(2).to_numpy(),p[m]
                tp,fp,fn,tn = (pred&y).sum(),(pred&~y).sum(),(~pred&y).sum(),(~pred&~y).sum()
                tables.append([name,limit,day,y.sum(),average_precision_score(y,df.score[m]),
                               tp/pred.sum(),tp/y.sum(),fp/(~y).sum(),2*tp/(y.sum()+pred.sum()),tp,fp,fn,tn])
    result = pd.DataFrame(tables,columns="model budget day pos ap precision recall fpr f1 tp fp fn tn".split())
    result.to_csv(dest/"comparison.csv",index=False)
    pd.DataFrame(cuts,columns=["model","budget","day","cut"]).to_csv(dest/"cuts.csv",index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scaling",action="store_true")
    group.add_argument("--balance",action="store_true")
    group.add_argument("--gamma",action="store_true")
    compare(**vars(parser.parse_args()))
