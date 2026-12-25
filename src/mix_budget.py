"""Validate fixed blends and combine aligned outputs of existing CAN predictors."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

from check_study import ROOT, read, KEYS
from kernel_budget import cutoff
from kernel_mix import compare

OUT = ROOT/"v40"
OPTIONS = [(15,.25),(20,.1)]
KEY = ["split","record","frame"]


def combined(kernel, neural, weight):
    pd.testing.assert_frame_equal(kernel[KEY],neural[KEY])
    if kernel.duplicated(KEY).any() or kernel.empty:
        raise ValueError("Missing or duplicate keys")
    scores = (1-weight)*kernel.score + weight*neural.score
    if not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    return scores


def validate():
    OUT.mkdir()
    shutil.copyfile(__file__,OUT/"mix_budget.py")
    rows = []
    for seed in (42,43,44):
        dest = OUT/str(seed)
        compare(dest,[ROOT/"v32/rbf_soft_0.1",ROOT/f"v29/sample_{seed}"],[0,.1,.25,1])
        rows.append(read(dest/"comparison.csv").assign(seed=seed))
    all_rows = pd.concat(rows)
    all_rows.to_csv(OUT/"paired.csv",index=False)
    stats = all_rows.query("day=='all'").groupby(["model","budget"])[["recall","fpr","f1"]]
    stats.agg(["mean","std"]).to_csv(OUT/"summary.csv")
    kernel = read(ROOT/"v34/oof.csv")
    neural = read(ROOT/"v31/sample/oof.csv")
    ref = read(ROOT/"v25/outer.csv")
    columns = KEY+["session","label"]
    for df in (kernel,neural):
        pd.testing.assert_frame_equal(df[columns],ref[columns])
    configs = []
    for budget,weight in OPTIONS:
        scores = combined(kernel,neural,weight)
        y = kernel.label.eq(2)
        cut = cutoff(y,scores,budget/100)
        if not np.isfinite(cut) or (scores[~y]>=cut).mean()>budget/100:
            raise ValueError("Invalid threshold")
        configs.append(dict(budget=budget,mlp_weight=weight,cut=float(cut)))
        # Check all three held-out days against the stored ensemble decisions.
        path = ROOT/"v35"/f"mix_{round(100*weight)}"
        reported = read(path/"outer.csv")
        a,b = ROOT/"v32/rbf_soft_0.1", ROOT/"v30/sample"
        outer = combined(read(a/"outer.csv"),read(b/"outer.csv"),weight)
        pd.testing.assert_frame_equal(reported[KEYS],ref[KEYS])
        np.testing.assert_array_equal(outer,reported.score)
        for day in ref.date.unique():
            m = ref.date.eq(day)
            x,z = [read(p/f"{day}.csv") for p in (a,b)]
            for frame in (x,z):
                np.testing.assert_array_equal(frame["index"],ref.index[~m])
            inner = (1-weight)*x.score+weight*z.score
            limit = cutoff(y[~m],inner,budget/100)
            np.testing.assert_array_equal(outer[m]>=limit,reported.loc[m,f"alarm_{budget}"])
    (OUT/"config.json").write_text(json.dumps(configs,indent=2))


def apply(kernel_csv, mlp_csv, output):
    a,b = read(kernel_csv),read(mlp_csv)
    if not {"alarm_15","alarm_20"} <= set(a) or "alarm" not in b:
        raise ValueError("Expected kernel_model and predict_budget outputs in this order")
    result = a[KEY].copy()
    for spec in json.loads((OUT/"config.json").read_text()):
        budget = spec["budget"]
        scores = combined(a,b,spec["mlp_weight"])
        result[f"score_{budget}"] = scores
        result[f"alarm_{budget}"] = scores>=spec["cut"]
    result.to_csv(output,index=False,mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    tasks = parser.add_subparsers(dest="action",required=True)
    tasks.add_parser("validate")
    command = tasks.add_parser("predict")
    for arg in ("kernel","mlp","output"):
        command.add_argument(arg,type=Path)
    args = parser.parse_args()
    if args.action == "validate":
        validate()
    else:
        apply(args.kernel,args.mlp,args.output)
