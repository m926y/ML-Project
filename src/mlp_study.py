"""Matched-seed Train-only ablations for the CAN blend."""
import csv
import random
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from mlp_blend import blend
from soft_fusion import fit, transform, FEATURE_SETS
from vision_validate import ROOT, KEY, evaluate, snapshot, sha


def data():
    path = ROOT / "v25/manifest.csv"
    if sha(path) != "4cb86b5c5ff7b9f9e30308c9260b7548ceed759502d39015bef43be84bc3b5cc":
        raise ValueError("Reaudit training split")
    manifest = pd.read_csv(path)
    df = pd.read_csv(ROOT.parent / "direction/train.csv")
    keys = KEY + ["can_sha256"]
    pd.testing.assert_frame_equal(df[keys], manifest[keys])
    pd.testing.assert_frame_equal(df[KEY+["label"]], pd.read_csv(ROOT/"v25/outer.csv")[KEY+["label"]])
    if not df.split.eq("Train").all() or df.duplicated(KEY).any():
        raise ValueError("Unexpected frame keys")
    df[["date","session"]] = manifest[["date","session"]]
    omit = {"torque_signed", "torque_spread", "angle_signed", "angle_spread"}
    cols = FEATURE_SETS["C+R+V"] + [c for c in df.loc[:, "lane_low":"lane_diff_spread"] if c not in omit]
    if len(cols) != 48 or not np.isfinite(df[cols]).all().all():
        raise ValueError("Unexpected feature matrix")
    return df, cols


@torch.no_grad()
def score(model, df):
    x = torch.Tensor(transform(model, df))
    return np.mean([net(x).flatten().sigmoid().numpy() for net in model["networks"]], axis=0)


def run(df, cols, out, variant, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out.mkdir()
    snapshot(out)
    with (out/"epochs.csv").open("x", newline="") as f:
        log = csv.writer(f)
        log.writerow("run fold softness seed epoch lr loss elapsed val_loss val_ap best stop".split())

        def predict(tr, va, fold):
            parts = []
            for width in (0, .16):
                start = time.perf_counter()

                def record(s, epoch, loss):
                    if not np.isfinite(loss):
                        raise ValueError("Invalid loss")
                    log.writerow([out.name, fold, width, s, epoch, .002, loss,
                                  time.perf_counter()-start, "NA", "NA", "NA",
                                  "fixed" if epoch == 20 else ""])

                model = fit(df[tr], cols, softness=width, epoch_log=record,
                            seeds=(seed,), variant=variant, include_svm=False)
                parts.append(score(model, df[va]))
            return blend(*parts)

        evaluate(df, predict, out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    dest = ROOT/"v29"
    dest.mkdir()
    df, cols = data()
    (dest/"inputs.txt").write_text(str([sha(ROOT.parent/"direction/train.csv"), cols]))
    with threadpool_limits(1):
        for seed in (42, 43, 44):
            for variant in ("base", "mass", "sample", "norm"):
                run(df, cols, dest/f"{variant}_{seed}", variant, seed)
