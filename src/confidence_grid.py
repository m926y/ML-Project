"""Train-only paired evaluation of static and temporal confidence weights."""
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from blend_study import ROOT, assess, data, kernels, sha, snapshot, sources
from check_blend import compare
from check_study import read
from confidence_study import SETS, CHANGE

GRID = {f"s{s}_t{t}": (s/100,t/100)
        for s in (150,200,250,300) for t in (100,125,150,175,200)}
BASE = "s200_t100"
OUT = ROOT/"v49"


def weights(cols,name):
    static,temporal = GRID[name]
    if not (SETS["static"] | CHANGE).issubset(cols):
        raise ValueError("Missing confidence columns")
    w = np.array([static if c in SETS["static"] else temporal if c in CHANGE else 1.
                  for c in cols])
    return np.sqrt(w/w.mean())


def run():
    OUT.mkdir()
    snapshot(OUT)
    df,cols = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed training features")
    neural = sources(df)
    models = {}
    for name in GRID:
        dest = OUT/name
        dest.mkdir()
        scores = kernels(df,cols,dest,np.array([.16]),weights(cols,name))
        models[name] = {k:v[:,0] for k,v in scores.items()}
        if name == BASE:
            for split,z in models[name].items():
                ref = read(ROOT/"v47/static"/f"kernel_{split}.csv")
                np.testing.assert_allclose(z,ref["0.16"],atol=1e-12,rtol=0)
    assess(df,OUT,neural,models)
    screen = compare(OUT,BASE)
    valid = screen[screen.ensemble & screen.budget.eq(15) & screen.paired_pass]
    if not valid.empty:
        best = valid.sort_values(["worst","recall","f1"],ascending=False).iloc[0]["name"]
        (OUT/"choice.json").write_text(json.dumps(dict(name=best,weights=GRID[best])))


def blend(margin=False):
    dest = ROOT/("v51" if margin else "v50")
    limits = {}
    dest.mkdir()
    snapshot(dest)
    df,cols = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed training features")
    neural = sources(df)
    models,ratios = {},{}
    for name in GRID:
        scores = {}
        for day in neural["ensemble"]:
            frame = read(OUT/name/f"kernel_{day}.csv")
            idx = df.index if day=="outer" else df.index[df.date.ne(day)]
            np.testing.assert_array_equal(frame["index"],idx)
            scores[day] = frame["0.16"].to_numpy()
        if margin:
            for limit in ([12,13,14,15] if name==BASE else [12,13,14]):
                key = f"{name}_b{limit}"
                models[key],ratios[key],limits[key] = scores,.25,limit
            continue
        for pct in range(10,51,5):
            key = f"{name}_m{pct}"
            models[key],ratios[key] = scores,pct/100
    assess(df,dest,neural,models,ratios,limits)
    screen = compare(dest,BASE+("_b15" if margin else "_m25"))
    valid = screen[screen.ensemble & screen.paired_pass]
    if not valid.empty:
        best = valid.sort_values(["worst","recall","f1"],ascending=False).iloc[0]["name"]
        name = best.rsplit("_",1)[0]
        (dest/"choice.json").write_text(json.dumps(dict(name=best,weights=GRID[name],mlp=ratios[best],limit=limits.get(best,15))))


if __name__=="__main__":
    with threadpool_limits(1):
        if sys.argv[1:] == ["--margin"]:
            blend(True)
        elif sys.argv[1:] == ["--blend"]:
            blend()
        elif len(sys.argv)==1:
            run()
        else:
            raise SystemExit("Expected --margin or --blend")
