"""Evaluate a fixed mean of matched seed predictions with nested thresholds."""
import numpy as np
import pandas as pd
from check_study import read, verify, KEYS
from vision_validate import ROOT, evaluate, snapshot


def combine(variant, ref):
    sources = [ROOT/"v29"/f"{variant}_{seed}" for seed in (42,43,44)]
    dest = ROOT/"v30"/variant
    dest.mkdir(parents=True)
    snapshot(dest)
    for path in sources:
        verify(path, ref)
    outer = np.mean([read(path/"outer.csv").score for path in sources], axis=0)
    inner = {}
    for day in ref.date.unique():
        scores = [read(path/f"{day}.csv").set_index("index").score for path in sources]
        inner[day] = pd.concat(scores,axis=1).mean(axis=1,skipna=False)

    def predict(tr, va, name):
        day, fold = name.split("_")
        if fold == "refit":
            return outer[va]
        return inner[day].loc[ref.index[va]].to_numpy()

    evaluate(ref[KEYS].copy(), predict, dest)
    return verify(dest, ref).assign(variant=variant)


if __name__ == "__main__":
    reference = read(ROOT/"v25/outer.csv")
    results = pd.concat([combine(v, reference) for v in ("base","mass","sample","norm")])
    results.to_csv(ROOT/"v30/ensemble.csv",index=False,mode="x")
