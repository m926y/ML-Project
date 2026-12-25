"""Isolate lane confidence level, imbalance and temporal variation."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from blend_study import ROOT, assess, data, kernels, sha, snapshot, sources
from check_blend import compare
from group_kernel import group, scale

LEVEL = {"op_ll_left_prob","op_ll_right_prob","lane_low","lane_high"}
SIDE = {"ll_diff_signed","lane_diff_signed","confidence_gap","lane_left_share"}
CHANGE = {"ll_diff_delta","ll_diff_spread","lane_diff_delta","lane_diff_spread"}
SETS = {"level":LEVEL,"side":SIDE,"change":CHANGE,
        "static":LEVEL|SIDE,"vary":LEVEL|CHANGE,"contrast":SIDE|CHANGE}


def factors(cols,chosen):
    if not chosen.issubset(cols):
        raise ValueError("Unknown feature")
    x = np.array([2. if c in chosen else 1. for c in cols])
    return np.sqrt(x/x.mean())


def run():
    out = ROOT/"v47"
    out.mkdir()
    snapshot(out)
    df,cols = data()
    if sha(ROOT.parent/"direction/train.csv")!="48acb242c2ab51d8d8c6b56751b44b28a58027eab0f1c8d7747de6c716d99718":
        raise ValueError("Unexpected data")
    neural = sources(df)
    models = {}
    for name,selected in {"w16":set(),"all_conf":{c for c in cols if group(c)=="confidence"},**SETS}.items():
        dest = out/name
        dest.mkdir()
        v = factors(cols,selected) if selected else None
        if name=="all_conf":
            np.testing.assert_array_equal(v,scale(cols,"confidence",2.))
        (dest/"features.json").write_text(json.dumps(sorted(selected)))
        values = kernels(df,cols,dest,np.array([.16]),v)
        models[name] = {k:x[:,0] for k,x in values.items()}
    assess(df,out,neural,models)
    compare(out)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
