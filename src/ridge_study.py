"""Paired Train-only regularization study at a fixed MLP weight."""
import json
import sys
from check_study import read
import numpy as np
from threadpoolctl import threadpool_limits
from blend_study import ROOT, assess, data, kernels, sha, snapshot, sources
from check_blend import compare

OUT = ROOT/"v53"
ALPHAS = {("w16" if a==100 else f"ridge{a}"):a/1000
          for a in (10,25,50,75,100,125,150,200,300,500,1000,2000)}


def choose(screen):
    rows = screen[(screen.budget==20) & (screen.name!="w16")]
    eligible = rows.groupby("name").fpr.max()
    options = rows[rows.ensemble & rows.name.isin(eligible[eligible<=.2].index)]
    if options.empty:
        raise ValueError("No feasible comparison")
    if not options.paired_pass.any() and options.name.str.contains("_").all():
        base = screen[screen.ensemble & screen.budget.eq(20) & screen.name.eq("w16")].iloc[0]
        return options[options.f1>base.f1].sort_values("f1",ascending=False).iloc[0]
    return options.sort_values(["paired_pass","recall","worst","f1"],ascending=False).iloc[0]


def run():
    OUT.mkdir()
    snapshot(OUT)
    df,cols = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed training features")
    neural = sources(df)
    models = {}
    for name,alpha in ALPHAS.items():
        dest = OUT/name
        dest.mkdir()
        scores = kernels(df,cols,dest,np.array([.16]),alpha=alpha)
        models[name] = {k:v[:,0] for k,v in scores.items()}
    assess(df,OUT,neural,models)
    best = choose(compare(OUT))
    name = best["name"]
    choice = dict(name=name,alpha=ALPHAS[name],paired_pass=bool(best.paired_pass))
    (OUT/"choice.json").write_text(json.dumps(choice))
    print(choice)


def dual():
    out = ROOT/"v54"
    out.mkdir()
    snapshot(out)
    df,_ = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed data")
    neural = sources(df)
    models = {}
    for group in ("w16","level","side","change","static","vary","contrast","all_conf"):
        scores = {}
        for day in neural["ensemble"]:
            frame = read(ROOT/"v47"/group/f"kernel_{day}.csv")
            idx = df.index if day=="outer" else df.index[df.date.ne(day)]
            np.testing.assert_array_equal(frame["index"],idx)
            scores[day] = frame["0.16"].to_numpy()
        if group=="w16":
            models[group] = scores
            continue
        for pct in (10,25,40,50,60,75,90):
            w = pct/100
            models[f"{group}_{pct}"] = {d:(1-w)*models["w16"][d]+w*z for d,z in scores.items()}
    assess(df,out,neural,models)
    best = choose(compare(out))
    (out/"choice.json").write_text(json.dumps(dict(name=best["name"],paired_pass=bool(best.paired_pass))))


if __name__=="__main__":
    with threadpool_limits(1):
        dual() if sys.argv[1:]==["--dual"] else run()
