"""Nested date/session validation. No candidate checkpoints are written."""
import csv
import sys
import time
import shutil
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from alarm_policy import thresholds
from vision_audit import KEY, OUT, sha
from soft_fusion import features, fit, components
from mlp_blend import blend

ROOT = OUT / "vision"


def can_scores(df, cols, tr, va, fold, logger):
    parts = []
    for width in (0, .16):
        start = time.perf_counter()

        def record(seed, epoch, loss):
            if not np.isfinite(loss):
                raise ValueError("Invalid loss")
            logger.writerow(["v25", fold, width, seed, epoch, .002, loss,
                             time.perf_counter()-start, "NA", "NA", "NA", "fixed" if epoch == 20 else ""])

        model = fit(df[tr], cols, softness=width, epoch_log=record)
        parts.append(components(model, df[va])[1])
    return blend(*parts)


def evaluate(df, predict, out):
    y = df.label.eq(2).to_numpy()
    scores = np.full(len(df), np.nan)
    alarms = {k: np.zeros(len(df), bool) for k in "AC"}
    cuts = []
    for day in sorted(df.date.unique()):
        outer = df.date.eq(day).to_numpy()
        inner = np.full(len(df), np.nan)
        for session in sorted(df.session[~outer].unique()):
            val = df.session.eq(session).to_numpy()
            if (val & outer).any():
                raise ValueError("Session across outer boundary")
            inner[val] = predict(~(outer | val), val, f"{day}_s{session}")
        if not np.isfinite(inner[~outer]).all():
            raise ValueError("Incomplete inner scores")
        pd.DataFrame(dict(index=df.index[~outer], score=inner[~outer])).to_csv(out / f"{day}.csv", index=False)
        limits = thresholds(y[~outer], inner[~outer])
        scores[outer] = predict(~outer, outer, f"{day}_refit")
        for k in alarms:
            alarms[k][outer] = scores[outer] >= limits[k]
            cuts.append([day, k, limits[k]])
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete outer scores")
    pd.DataFrame(cuts, columns=["day","policy","cut"]).to_csv(out / "cuts.csv", index=False)
    df[KEY+["date","session","label"]].assign(score=scores, **alarms).to_csv(out / "outer.csv", index=False)
    rows = []
    for day in [*sorted(df.date.unique()), "all"]:
        mask = (df.date.eq(day) | (day == "all")).to_numpy()
        for k, pred in alarms.items():
            t, p = y[mask], pred[mask]
            tp, fp, fn = (t&p).sum(), (~t&p).sum(), (t&~p).sum()
            rows.append([day, k, len(t), t.sum(), average_precision_score(t,scores[mask]),
                         tp/max(1,p.sum()), tp/t.sum(), 2*tp/(t.sum()+p.sum()), fp/(~t).sum(), fp, fn])
    table = pd.DataFrame(rows, columns="day policy n pos ap precision recall f1 fpr fp fn".split())
    table.to_csv(out / "metrics.csv", index=False)
    print(table.to_string(index=False))


def snapshot(out):
    src = out / "source"
    src.mkdir()
    for file in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(file, src / file.name)
    (out / "environment.txt").write_text(str([sys.argv, platform.python_version(), torch.__version__,
        sklearn.__version__, pd.__version__, np.__version__, sha(ROOT/"v25"/"manifest.csv")]))


if __name__ == "__main__":
    out = ROOT / "v25"
    snapshot(out)
    torch.set_num_threads(1)
    with threadpool_limits(1), (out / "epochs.csv").open("x", newline="") as f:
        logger = csv.writer(f)
        logger.writerow("run fold softness seed epoch lr loss elapsed val_loss val_ap best stop".split())
        df, cols = features("Train")
        manifest = pd.read_csv(out / "manifest.csv")
        pd.testing.assert_frame_equal(df[KEY+["can_sha256"]], manifest[KEY+["can_sha256"]])
        df[["session","date"]] = manifest[["session","date"]]
        evaluate(df, lambda tr,va,name: can_scores(df, cols, tr, va, name, logger), out)
