"""Train on grouped CAN windows, then evaluate the frozen soft-label ensemble."""
import argparse
import json
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch import nn

from direction import MODELS, dataset
from experiment import metrics
from optimize import FEATURE_SETS
from preprocess import FLAGS


def features(split):
    frame, extra = dataset(split, use_cache=False)
    if split == "Train":
        # Match the numerical precision of the original direction/train.csv.
        frame = pd.read_csv(StringIO(frame.to_csv(index=False)))
    omit = {"torque_signed", "torque_spread", "angle_signed", "angle_spread"}
    cols = FEATURE_SETS["C+R+V"] + [c for c in extra if c not in omit]
    return frame, cols


def transform(model, frame):
    z = model["imputer"].transform(frame[model["columns"]])
    x = model["scaler"].transform(z)
    for name in model.get("unscaled", FLAGS + ["lane_left_share"]):
        i = model["columns"].index(name)
        x[:, i] = z[:, i]
    return x


def fit(frame, cols, *, softness=.08, unscaled=(), epoch_log=None,
        seeds=(42, 137), variant="base", include_svm=True):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(frame[cols])
    scaler = StandardScaler().fit(imputer.transform(frame[cols]))
    model = dict(imputer=imputer, scaler=scaler, columns=cols, networks=[])
    if unscaled:
        model["unscaled"] = [c for c in FLAGS + ["lane_left_share"] if c in cols] + list(unscaled)
    a = transform(model, frame)
    y = frame.label.eq(2).to_numpy()
    if include_svm:
        model["svc"] = SVC(C=3, gamma=.01, class_weight="balanced").fit(a, y)
    x = torch.Tensor(a)
    if softness == 0:
        target = torch.tensor(y, dtype=torch.float32)
    else:
        error = torch.tensor(frame.lka_error_mean.to_numpy(), dtype=torch.float32)
        target = torch.sigmoid((error - .25) / softness)
    if variant not in {"base", "mass", "sample", "norm"}:
        raise ValueError(variant)
    ratio = torch.tensor((~y).sum() / y.sum())
    if softness and variant == "mass":
        ratio = (1-target).sum() / target.sum()
    sample_weights = None
    if softness and variant == "sample":
        sample_weights = torch.where(torch.tensor(y), ratio.float(), 1.)
        ratio = torch.tensor(1.)
    loss = nn.BCEWithLogitsLoss(pos_weight=ratio)
    for seed in seeds:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(len(cols), 64), nn.ReLU(), nn.Dropout(.25),
                            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.15), nn.Linear(32, 1))
        if variant == "norm":
            net = nn.Sequential(net[0], nn.LayerNorm(64), net[1], net[2],
                                net[3], nn.LayerNorm(32), net[4], net[5], net[6])
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
        for epoch in range(1, 21):
            total = 0.
            for idx in torch.randperm(len(a)).split(256):
                opt.zero_grad()
                logits = net(x[idx]).flatten()
                if sample_weights is None:
                    batch_loss = loss(logits, target[idx])
                else:
                    batch_loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, target[idx], weight=sample_weights[idx])
                batch_loss.backward()
                if epoch_log is not None:
                    total += batch_loss.item() * len(idx)
                opt.step()
            if epoch_log is not None:
                epoch_log(seed, epoch, total / len(a))
        model["networks"].append(net.eval())
    return model


@torch.no_grad()
def components(model, frame):
    a = transform(model, frame)
    margin = model["svc"].decision_function(a)
    neural = [net(torch.Tensor(a)).flatten().sigmoid().numpy() for net in model["networks"]]
    return 1 / (1 + np.exp(-margin)), np.mean(neural, axis=0)


def predict(model, frame):
    svm, neural = components(model, frame)
    return (svm + neural) / 2


def validate(frame, cols, groups):
    y = frame.label.eq(2).to_numpy()
    scores = np.zeros(len(y))
    aps, recalls = [], []
    for group in np.unique(groups):
        mask = groups == group
        tr, va = frame.loc[~mask], frame.loc[mask]
        if set(tr.can_sha256).intersection(va.can_sha256):
            raise ValueError("Duplicate CAN window across folds")
        scores[mask] = predict(fit(tr, cols), va)
        if np.unique(y[mask]).size == 2:
            aps.append(average_precision_score(y[mask], scores[mask]))
            fpr, tpr, _ = roc_curve(y[mask], scores[mask], drop_intermediate=False)
            recalls.append(tpr[fpr <= .28].max())
    print("Mean AP, mean and minimum recall at FPR <= .28", np.mean(aps),
          np.mean(recalls), min(recalls), flush=True)
    return scores


def train(frame, cols, path):
    times = frame.wall_start
    blocks = times.sort_values().diff().gt(1800).cumsum().reindex(frame.index).to_numpy()
    days = pd.to_datetime(times, unit="s", utc=True).dt.date.to_numpy()
    scores = validate(frame, cols, blocks)
    dates = validate(frame, cols, days)
    y = frame.label.eq(2).to_numpy()
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    tp = tpr * y.sum()
    f1 = 2 * tp / (y.sum() + tp + fpr * (~y).sum())
    threshold = thresholds[np.argmax(np.where(fpr <= .28, f1, -1))]
    for name, values in [("blocks", scores), ("dates", dates)]:
        print(name, threshold, metrics(y, values, threshold))
    for group in np.unique(blocks):
        mask = blocks == group
        if not y[mask].any():
            print("All-normal block FP / size", (scores[mask] >= threshold).sum(), mask.sum())
    model = fit(frame, cols)
    model["threshold"] = threshold
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        joblib.dump(model, handle, compress=3)


def evaluate(path):
    model = joblib.load(path)
    frame, _ = features("Test")
    scores = predict(model, frame)
    y = frame.label.eq(2).to_numpy()
    print(json.dumps(metrics(y, scores, model["threshold"]), indent=2))
    short = frame.raw_rows.eq(1).to_numpy()
    print("Single-sample FP / negatives", ((scores >= model["threshold"]) & short & ~y).sum(),
          (short & ~y).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--model", type=Path, default=MODELS / "soft_fusion.joblib")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.stage == "train":
            if args.model.exists():
                parser.error("Choose an unused --model path")
            train(*features("Train"), args.model)
        else:
            from retired import existing
            evaluate(existing(args.model) if args.model == MODELS / "soft_fusion.joblib" else args.model)
