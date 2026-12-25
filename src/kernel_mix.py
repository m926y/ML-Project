"""Fixed convex combinations of paired out-of-fold predictions."""
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
from check_study import ROOT, KEYS, verify, read
from kernel_budget import cutoff


def compare(dest, sources, weights):
    dest.mkdir()
    for file in ("kernel_mix.py", "kernel_budget.py", "check_study.py"):
        shutil.copyfile(Path(__file__).with_name(file), dest/file)
    a,b = sources
    ref = read(ROOT/"v25/outer.csv")
    for path in sources:
        verify(path, ref)
    rows, cuts = [], []
    for w in weights:
        tag = f"mix_{round(100*w)}"
        folder = dest/tag
        folder.mkdir()
        def combine(file):
            return (1-w)*read(a/file).score + w*read(b/file).score
        df = ref[KEYS].copy()
        df["score"] = combine("outer.csv")
        for day in sorted(df.date.unique()):
            m = df.date.eq(day)
            file = f"{day}.csv"
            inner = combine(file)
            pd.DataFrame(dict(index=df.index[~m],score=inner)).to_csv(folder/file,index=False)
            y = df.label[~m].eq(2).to_numpy()
            for budget in (.15,.20):
                cut = cutoff(y,inner,budget)
                cuts.append([tag,day,budget,cut])
                df.loc[m,f"alarm_{int(budget*100)}"] = (df.score[m]>=cut).to_numpy()
        df.to_csv(folder/"outer.csv",index=False)
        for budget in (15,20):
            pred = df[f"alarm_{budget}"].to_numpy(bool)
            for day in [*sorted(df.date.unique()), "all"]:
                m = df.date.eq(day) | (day=="all")
                y,p = df.label[m].eq(2).to_numpy(),pred[m]
                tp,fp,fn = (y&p).sum(),(~y&p).sum(),(y&~p).sum()
                rows.append([tag,budget,day,y.sum(),tp/p.sum(),tp/y.sum(),fp/(~y).sum(),
                             2*tp/(p.sum()+y.sum()),fp,fn])
    table = pd.DataFrame(rows,columns="model budget day pos precision recall fpr f1 fp fn".split())
    table.to_csv(dest/"comparison.csv",index=False)
    pd.DataFrame(cuts,columns=["model","day","budget","cut"]).to_csv(dest/"cuts.csv",index=False)
    print(table[table.day=="all"].round(4).to_string(index=False))
    print(table[table.day!="all"].groupby(["budget","model"]).agg({"fpr":"max","recall":"min"}).round(4))


if __name__ == "__main__":
    compare(ROOT/"v35",[ROOT/"v32/rbf_soft_0.1", ROOT/"v30/sample"],[0,.1,.25,.5,.75,1])
