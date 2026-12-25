"""Verify nested predictions and report paired statistics without loading models."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]/"results"/"vision"
KEYS = ["split","record","frame","date","session","label"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify(folder, reference):
    df = read(folder/"outer.csv")
    pd.testing.assert_frame_equal(df[KEYS], reference[KEYS])
    assert len(df) == 2409 and not df.duplicated(KEYS[:3]).any()
    assert np.isfinite(df.score).all()
    cuts = read(folder/"cuts.csv").set_index(["day","policy"])
    for day in df.date.unique():
        mask = df.date == day
        scores = read(folder/f"{day}.csv").set_index("index").score
        assert np.array_equal(scores.index, df.index[~mask])
        assert np.isfinite(scores).all()
        y = df.label[~mask].eq(2).to_numpy()
        order = np.argsort(-scores.to_numpy())
        s = scores.to_numpy()[order]
        n = np.r_[0, np.where(np.diff(s))[0]+1, len(s)]
        tp = np.r_[0, y[order].cumsum()][n]
        fp = n - tp
        best = {"A": np.argmax(2*tp/(n+y.sum())),
                "C": np.argmax(np.where(fp*5 <= (~y).sum(),tp,-1))}
        for policy, idx in best.items():
            cut = cuts.loc[(day,policy),"cut"]
            assert cut == (s[n[idx]-1] if n[idx] else np.inf)
            assert np.array_equal(df.score[mask] >= cut, df.loc[mask,policy])
    rows = []
    for policy in "AC":
        y, pred = df.label.eq(2), df[policy]
        tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
        daily = pred[y].groupby(df.date[y]).mean()
        rows.append(dict(policy=policy, ap=average_precision_score(y,df.score),
                         precision=tp/(tp+fp), recall=tp/y.sum(), f1=2*tp/(2*tp+fp+fn),
                         fpr=fp/(~y).sum(), fp=fp, fn=fn, worst=daily.min(), **daily.to_dict()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ref = read(ROOT/"v25/outer.csv")
    for name in ["v25","v28_rgb","v28"]:
        print(name, verify(ROOT/name, ref).round(4).to_string(index=False))
    rows = []
    dest = ROOT/"v29"
    for variant in ["base","mass","sample","norm"]:
        for seed in (42,43,44):
            folder = dest/f"{variant}_{seed}"
            epochs = read(folder/"epochs.csv")
            assert len(epochs) == 600 and np.isfinite(epochs.loss).all()
            assert not epochs.duplicated(["fold","softness","epoch"]).any()
            rows.append(verify(folder, ref).assign(variant=variant,seed=seed))
    results = pd.concat(rows)
    results.to_csv(dest/"paired.csv",index=False,mode="x")
    groups = results.drop(columns="seed").groupby(["variant","policy"])
    for label,table in (("mean",groups.mean()),("sd",groups.std())):
        print(label,table.round(4).to_string())
        table.to_csv(dest/f"{label}.csv",mode="x")
