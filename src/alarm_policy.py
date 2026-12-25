"""Compare fixed alarm policies on session and date out-of-fold predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from experiment import metrics
from optimize import FEATURE_SETS

BASE = FEATURE_SETS["C+R+V"]


def original(frame):
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         RobustScaler(), SVC(C=3, gamma=.15, class_weight="balanced"))
    return pipe.fit(frame[BASE], frame.label.eq(2))


def splits(frame):
    t = frame.wall_start
    return dict(session=t.sort_values().diff().gt(1800).cumsum().reindex(frame.index).to_numpy(),
                date=pd.to_datetime(t, unit="s", utc=True).dt.date.to_numpy())


def folds(frame, groups):
    for group in np.unique(groups):
        mask = groups == group
        if set(frame.can_sha256[mask]).intersection(frame.can_sha256[~mask]):
            raise ValueError("Duplicate CAN across validation boundary")
        yield mask


def thresholds(y, scores):
    fp, tp, cuts = roc_curve(y, scores, drop_intermediate=False)
    hits = tp * y.sum()
    f1 = 2 * hits / (y.sum() + hits + fp * (~y).sum())
    return {"A": cuts[np.argmax(f1)], "B": cuts[np.flatnonzero(tp >= .90)[0]],
            "C": cuts[np.argmax(np.where(fp <= .20, tp, -1))]}


def compare(frame, tables):
    y = frame.label.eq(2).to_numpy()
    rows = []
    for name, session_scores in tables["session"].items():
        cuts = thresholds(y, session_scores)
        for split, groups in splits(frame).items():
            scores = tables[split][name]
            aps = [average_precision_score(y[m], scores[m]) for m in folds(frame, groups)
                   if np.unique(y[m]).size == 2]
            for policy, cut in cuts.items():
                row = metrics(y, scores, cut)
                rows.append(dict(model=name, split=split, policy=policy, threshold=cut,
                                 group_ap=np.mean(aps), fpr=row["fp"] / (~y).sum(), **row))
    return pd.DataFrame(rows)


def scores_for(frame, cols, softness, groups):
    from soft_fusion import fit, components
    table = pd.DataFrame(index=frame.index, columns=["mlp", "fusion", "svc"], dtype=float)
    for mask in folds(frame, groups):
        svm, net = components(fit(frame[~mask], cols, softness=softness), frame[mask])
        table.loc[mask, :] = np.column_stack([net, (svm + net) / 2, svm])
    return table


def outer_dates(frame, cols, softness):
    """Choose thresholds inside each outer training set, using its remaining sessions."""
    from soft_fusion import fit, components
    y = frame.label.eq(2).to_numpy()
    decisions = {p: np.zeros(len(frame), dtype=bool) for p in "ABC"}
    for mask in folds(frame, splits(frame)["date"]):
        tr = frame[~mask]
        scores = scores_for(tr, cols, softness, splits(tr)["session"])
        cuts = thresholds(y[~mask], scores.mlp)
        _, net = components(fit(tr, cols, softness=softness), frame[mask])
        for policy, cut in cuts.items():
            decisions[policy][mask] = net >= cut
            v = decisions[policy][mask]
            print(splits(frame)["date"][mask][0], policy, round(cut, 6),
                  "recall", v[y[mask]].mean(), "FPR", v[~y[mask]].mean(), flush=True)
    for policy, alarms in decisions.items():
        row = metrics(y, alarms.astype(float), .5)
        print(policy, {k: row[k] for k in ("precision", "recall", "f1", "fp", "fn")})


def freeze(frame, cols, tables, path):
    import joblib
    from soft_fusion import fit
    y = frame.label.eq(2).to_numpy()
    cuts = {}
    for name in ("mlp", "fusion"):
        cuts[name] = thresholds(y, tables["session"][name])
        cuts[name]["D"] = max(cuts[name]["C"], thresholds(y, tables["date"][name])["C"])
    bundle = dict(model=fit(frame, cols, softness=.16), cuts=cuts)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as handle:
        joblib.dump(bundle, handle, compress=3)


def evaluate(bundle, frame):
    from soft_fusion import components
    svc, net = components(bundle["model"], frame)
    y = frame.label.eq(2).to_numpy()
    short = frame.raw_rows.eq(1).to_numpy()
    for name, scores in (("mlp", net), ("fusion", (svc + net) / 2)):
        for policy, cut in bundle["cuts"][name].items():
            print(name, policy, cut, metrics(y, scores, cut),
                  "short FP", ((scores >= cut) & short & ~y).sum())


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import joblib
    import torch
    from threadpoolctl import threadpool_limits
    from soft_fusion import features, MODELS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate", "outer"])
    parser.add_argument("--model", type=Path, default=MODELS / "alarm16.joblib")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.stage == "evaluate":
            evaluate(joblib.load(args.model), features("Test")[0])
        elif args.stage == "outer":
            outer_dates(*features("Train"), .16)
        else:
            if args.model.exists():
                parser.error("Use a new --model path")
            frame, cols = features("Train")
            tables = {s: scores_for(frame, cols, .16, g) for s, g in splits(frame).items()}
            print(compare(frame, tables).to_string(index=False))
            freeze(frame, cols, tables, args.model)
