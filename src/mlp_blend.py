"""Validate a hard/soft MLP blend and evaluate its frozen operating point."""
import argparse
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from alarm_policy import folds, splits, thresholds
from experiment import metrics
from soft_fusion import MODELS, components, features, fit

HARD_WEIGHT = .25
# Session OOF threshold for the original 2,409 training windows and stored weights.
CUTOFF = .38457728177309036


def blend(hard, soft, weight=HARD_WEIGHT):
    return weight * hard.astype(float) + (1 - weight) * soft.astype(float)


def scores(tr, va, cols):
    return np.column_stack([components(fit(tr, cols, softness=w), va)[1]
                            for w in (0, .16)])


def session_scores(frame, cols):
    result = np.empty((len(frame), 2))
    for mask in folds(frame, splits(frame)["session"]):
        result[mask] = scores(frame[~mask], frame[mask], cols)
    return result


def validate(frame, cols):
    y = frame.label.eq(2).to_numpy()
    rows = {}
    for mask in folds(frame, splits(frame)["date"]):
        tr = frame[~mask]
        inner = session_scores(tr, cols)
        outer = scores(tr, frame[mask], cols)
        a, b = [thresholds(y[~mask], z)["A"] for z in inner.T]
        for weight in (0, .25, .5, .75, 1):
            direct = thresholds(y[~mask], blend(*inner.T, weight))["A"]
            for rule, cut in (("direct", direct), ("average", weight*a + (1-weight)*b)):
                decision = blend(*outer.T, weight) >= cut
                pred, recalls = rows.setdefault((weight, rule), (np.zeros(len(y), bool), []))
                pred[mask] = decision
                recalls.append(decision[y[mask]].mean())
    for key, (pred, recalls) in rows.items():
        r = metrics(y, pred.astype(float), .5)
        print(key, "F1/FP/FN", r["f1"], r["fp"], r["fn"], "recall", recalls)
    cut = thresholds(y, blend(*session_scores(frame, cols).T))["A"]
    print("Session OOF threshold", cut)


def evaluate(cut):
    hard = joblib.load(MODELS / "trio12.joblib")["hard"]
    soft = joblib.load(MODELS / "alarm16.joblib")["model"]
    test, _ = features("Test")
    z = blend(components(hard, test)[1], components(soft, test)[1])
    y = test.label.eq(2).to_numpy()
    print(metrics(y, z, cut))
    print("Single-sample FP", ((z >= cut) & ~y & test.raw_rows.eq(1).to_numpy()).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validate", "evaluate"])
    parser.add_argument("--threshold", type=float, default=CUTOFF)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.stage == "validate":
            validate(*features("Train"))
        else:
            evaluate(args.threshold)
