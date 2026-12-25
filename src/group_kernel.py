"""Rebalance related feature groups in the RBF distance, keeping total weight fixed."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from blend_study import ROOT, assess, data, kernels, sha, snapshot, sources


def group(c):
    if "lane" in c or "ll_" in c or c=="confidence_gap":
        return "confidence"
    if "gap" in c or c=="relative_curvature_bias":
        return "tracking"
    if c.endswith(("_delta","_spread","_sd")):
        return "motion"
    return "state"


def scale(cols, name, factor):
    weights = np.array([factor if group(c)==name else 1. for c in cols])
    return np.sqrt(weights/weights.mean())


def run():
    out = ROOT/"v46"
    out.mkdir()
    snapshot(out)
    df,cols = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Changed inputs")
    neural = sources(df)
    widths = np.array([.08,.16])
    recipes = {"base":None}
    for name in ("confidence","tracking","motion","state"):
        for factor in (.5,2.):
            recipes[f"{name}_{factor:g}"] = scale(cols,name,factor)
    metadata = {k:dict(zip(cols,v.tolist())) for k,v in recipes.items() if v is not None}
    (out/"scales.json").write_text(json.dumps(metadata,indent=2))
    models = {}
    for name,v in recipes.items():
        dest = out/name
        dest.mkdir()
        values = kernels(df,cols,dest,widths,v)
        for i,suffix in enumerate(("w8","w16")):
            key = suffix if name=="base" else f"{name}_{suffix}"
            models[key] = {k:x[:,i] for k,x in values.items()}
        print(name,flush=True)
    assess(df,out,neural,models)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
