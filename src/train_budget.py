"""Train an optional CAN alarm model with a session-OOF false-positive budget."""
import argparse
import csv
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from alarm_policy import thresholds
from mlp_study import data, fit, score, blend
from vision_validate import ROOT, KEY, snapshot, sha

SEEDS = (42,43,44)


def predict(bundle, frame):
    # Match the order of operations in the paired seed evaluation.
    values = []
    for i in range(len(bundle["seeds"])):
        values.append(blend(*[score(dict(m, networks=[m["networks"][i]]), frame)
                              for m in bundle["models"]]))
    return np.mean(values, axis=0)


def train(variant, out, path):
    df, cols = data()
    if path.exists():
        raise FileExistsError(path)
    out.mkdir(parents=True)
    snapshot(out)
    random.seed(42)
    np.random.seed(42)
    with (out/"epochs.csv").open("x", newline="") as f:
        log = csv.writer(f)
        log.writerow("run fold softness seed epoch lr loss elapsed val_loss val_ap best stop".split())

        def build(frame, fold):
            models = []
            for width in (0,.16):
                start = time.perf_counter()

                def record(seed, epoch, loss):
                    if not np.isfinite(loss):
                        raise ValueError("Invalid loss")
                    log.writerow([out.name, fold, width, seed, epoch, .002, loss,
                                  time.perf_counter()-start, "NA","NA","NA",
                                  "fixed" if epoch == 20 else ""])

                models.append(fit(frame, cols, softness=width, epoch_log=record,
                                  seeds=SEEDS, variant=variant, include_svm=False))
            return dict(models=models, seeds=SEEDS, variant=variant, columns=cols,
                        hard_weight=.25, environment=(out/"environment.txt").read_text())

        scores = np.full(len(df), np.nan)
        for session in sorted(df.session.unique()):
            mask = df.session.eq(session)
            scores[mask] = predict(build(df[~mask], f"s{session}"), df[mask])
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete predictions")
        y = df.label.eq(2).to_numpy()
        cut = thresholds(y,scores)["C"]
        pred = scores >= cut
        if not np.isfinite(cut) or pred[~y].mean() > .20:
            raise ValueError("Invalid threshold")
        df[KEY+["label","session"]].assign(score=scores,C=pred).to_csv(out/"oof.csv", index=False)
        bundle = build(df, "full")
        bundle.update(threshold=cut, policy="C", manifest=sha(ROOT/"v25/manifest.csv"))
        with path.open("xb") as stream:
            joblib.dump(bundle,stream)
        loaded = joblib.load(path)
        np.testing.assert_array_equal(predict(bundle, df), predict(loaded, df))
        print(path,sha(path),"threshold",cut,"OOF FPR",pred[~y].mean(),"recall",pred[y].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant",choices=["sample","norm","mass","base"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        train(args.variant, ROOT/"v31"/args.variant,
              ROOT.parents[1]/"models"/f"budget_{args.variant}.joblib")
