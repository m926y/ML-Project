"""Train-only grouped selection and a separate evaluation of one frozen model."""
import argparse
from retired import existing
import hashlib
from io import StringIO
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiment import SEED, alert_threshold, metrics, plt, time_groups, clip_bootstrap
from optimize import FEATURE_SETS, window_features
from extension import extra_features
from sklearn.model_selection import StratifiedGroupKFold
from preprocess import DATA, OUT

DEST = OUT / "direction"
MODELS = OUT.parent / "models"
BASE = FEATURE_SETS["C+R+T+V"]
RAW = ["vEgo", "op_curvature_desired", "op_curvature_actual", "rcm_yaw_rate",
       "rcm_lateral_accel", "op_state_steer_angle", "op_state_steer_torque",
       "op_lane_left_prob", "op_lane_right_prob", "op_ll_left_prob", "op_ll_right_prob"]


def extract(row):
    path = DATA / row.split / row.record / f"can_{row.frame:04d}.csv"
    raw = pd.read_csv(path, usecols=RAW, dtype=float).replace([np.inf, -np.inf], np.nan)
    speed, desired, actual, yaw, accel, angle, torque, left, right, ll, rr = raw[RAW].to_numpy().T
    signals = dict(yaw=yaw, accel=accel, demand=speed**2 * desired,
                   yaw_gap=speed * (desired - actual), lat_gap=speed**2 * (desired - actual),
                   angle=angle, torque=torque, ll_diff=ll - rr, lane_diff=left - right)
    result = {"lane_low": np.nanmean(np.minimum(left, right)),
              "lane_high": np.nanmean(np.maximum(left, right))}
    for name, x in signals.items():
        result[name + "_signed"] = np.nanmean(x)
        result[name + "_delta"] = x[-1] - x[0]
        result[name + "_spread"] = np.nanstd(x)
    return result


def dataset(split, *, use_cache=True):
    cache = OUT / "optimization" / "features.csv"
    cached = use_cache and cache.exists()
    frames = pd.read_csv(cache if cached else OUT / "features.csv")
    df = frames.loc[frames.split.eq(split)].reset_index(drop=True)
    if split == "Train":
        df = df.loc[df.use_in_training].reset_index(drop=True)
    if not cached:
        paths = [DATA / r.split / r.record / f"can_{r.frame:04d}.csv" for r in df.itertuples()]
        # Match the two CSV handoffs in extension.py and optimize.py. Even tiny
        # float differences can change splits in the reference decision trees.
        for extract_features in (extra_features, window_features):
            df = df.join(pd.DataFrame([extract_features(p) for p in paths]))
            df = pd.read_csv(StringIO(df.to_csv(index=False)))
    extra = pd.DataFrame([extract(row) for row in df.itertuples()])
    return df.join(extra), extra.columns.tolist()


def select(df, extra):
    keys = ["record", "frame", "label"]
    if (OUT / "cv_assignments.csv").exists():
        assignment = pd.read_csv(OUT / "cv_assignments.csv")
    else:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        assignment = df[keys].copy()
        for k, (_, v) in enumerate(cv.split(df, df.label.eq(2), time_groups(df)), 1):
            assignment.loc[v, "fold"] = k
    df = df.merge(assignment[keys + ["fold"]], on=keys, how="left", validate="one_to_one")
    assert len(df) == len(assignment) and df.fold.notna().all()
    assert df.groupby(time_groups(df)).fold.nunique().max() == 1
    assert df.groupby("can_sha256").fold.nunique().max() == 1
    folds = [(np.flatnonzero(df.fold != k), np.flatnonzero(df.fold == k))
             for k in sorted(df.fold.unique())]
    y = df.label.eq(2).to_numpy()
    assert np.array_equal(y, df.lka_error_mean >= .25)
    groups = {"Original": BASE, "Magnitude": BASE + extra, "Signed": BASE + extra}
    rows, predictions = [], {}
    models = {}
    for name, columns in groups.items():
        x = df[columns].copy()
        if name == "Magnitude":
            x[extra] = x[extra].abs()
        for family, model in estimators().items():
            method = "decision_function" if isinstance(model, SVC) else "predict_proba"
            pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler() if isinstance(model, SVC) else 'passthrough', model)
            oof = cross_val_predict(pipeline, x, y, cv=folds, method=method, n_jobs=4)
            if method == "predict_proba":
                oof = oof[:, 1]
            scores = [average_precision_score(y[v], oof[v]) for _, v in folds]
            key = name + " " + family
            predictions[key] = oof
            models[key] = (pipeline, columns, method, name)
            rows.append(dict(candidate=key, cv_ap=np.mean(scores), sd=np.std(scores),
                             **{f"fold_{i+1}": s for i, s in enumerate(scores)}))
            print(key, np.mean(scores), flush=True)

    table = pd.DataFrame(rows).sort_values("cv_ap", ascending=False)
    table.to_csv(DEST / "validation.csv", index=False)
    key = table.iloc[0].candidate
    pipeline, columns, method, name = models[key]
    absolute = extra if name == "Magnitude" else []
    x = df[columns].copy()
    x[absolute] = x[absolute].abs()
    pipeline.fit(x, y)
    threshold = alert_threshold(y, predictions[key])
    df[keys + ["fold"]].assign(**predictions).to_csv(DEST / "oof.csv", index=False)
    lock = dict(candidate=key, columns=columns, absolute=absolute, threshold=threshold,
                method=method, cv_ap=table.iloc[0].cv_ap, oof=metrics(y, predictions[key], threshold))
    joblib.dump(pipeline, MODELS / "random_forest.joblib", compress=3)
    lock["sha256"] = hashlib.sha256((MODELS / "random_forest.joblib").read_bytes()).hexdigest()
    (MODELS / "lock.json").write_text(json.dumps(lock, indent=2))


def estimators():
    common = dict(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1)
    return {
        "ET3": ExtraTreesClassifier(**common, max_features=.7, min_samples_leaf=3),
        "ET10": ExtraTreesClassifier(**common, max_features="sqrt", min_samples_leaf=10),
        "RF5": RandomForestClassifier(**common, min_samples_leaf=5),
        "SVM": SVC(C=3, class_weight="balanced"),
    }


def evaluate():
    lock = json.loads(existing(MODELS / "lock.json").read_text())
    path = existing(MODELS / "random_forest.joblib")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["sha256"]
    pipeline = joblib.load(path)
    test, _ = dataset("Test")
    x = test[lock["columns"]].copy()
    absolute = lock["absolute"]
    x[absolute] = x[absolute].abs()
    scores = getattr(pipeline, lock["method"])(x)
    if scores.ndim == 2:
        scores = scores[:, 1]
    y = test.label.eq(2).to_numpy()
    threshold = lock["threshold"]
    report = metrics(y, scores, threshold)
    report["intervals"] = clip_bootstrap(test, y, scores, threshold)
    keys = ["record", "frame", "label"]
    test[keys].assign(score=scores, predicted=np.where(scores >= threshold, 2, 1)).to_csv(
        DEST / "test_predictions.csv", index=False)
    diagnose()
    oof = pd.read_csv(DEST / "oof.csv")
    train_y = oof.label.eq(2).to_numpy()
    archive = OUT / "optimization" / "test_predictions.csv"
    if not archive.exists():
        (DEST / "test.json").write_text(json.dumps(report, indent=2))
        print(report)
        return
    old = pd.read_csv(archive)
    joined = test.merge(old, on=keys, how="left", validate="one_to_one")
    assert joined.extra_trees_score.notna().all()
    weights = np.where(train_y, y.mean()/train_y.mean(), (~y).mean()/(~train_y).mean())
    rows = []
    for key, test_scores in [("Original ET3", joined.extra_trees_score), (lock["candidate"], scores)]:
        rows.append(dict(candidate=key, pooled_oof_ap=average_precision_score(train_y, oof[key]),
                         adjusted_ap=average_precision_score(train_y, oof[key], sample_weight=weights),
                         test_ap=average_precision_score(y, test_scores)))

    pd.DataFrame(rows).to_csv(DEST / "shift.csv", index=False)
    negative = joined.lka_error_mean
    bins = pd.cut(negative, [-np.inf, -.25, 0, .25, np.inf], right=False)
    joined.assign(old_alarm=joined.extra_trees_label.eq(2), new_alarm=scores >= threshold).groupby(
        bins, observed=True).agg(n=("frame", "size"), old_alerts=("old_alarm", "sum"),
                                  new_alerts=("new_alarm", "sum")).to_csv(DEST / "alerts.csv")
    (DEST / "test.json").write_text(json.dumps(report, indent=2))
    print(report, rows)
    plot()




def diagnose():
    frames = pd.read_csv(OUT / "features.csv")
    test = frames.loc[frames.split.eq("Test")].merge(
        pd.read_csv(DEST / "test_predictions.csv"), on=["record", "frame", "label"],
        validate="one_to_one")
    test["group"] = time_groups(test)
    test["alarm"] = test.predicted.eq(2)
    test["positive"] = test.label.eq(2)
    test["top30"] = test.score.rank(method="first", ascending=False).le(30)
    test.groupby("group").agg(
        records=("record", lambda x: ",".join(sorted(x.unique()))),
        n=("frame", "size"), distinct_files=("can_sha256", "nunique"),
        distinct_scores=("score", "nunique"), mean_error=("lka_error_mean", "mean"),
        mean_score=("score", "mean"), positives=("positive", "sum"),
        alarms=("alarm", "sum"), top30=("top30", "sum")
    ).sort_values("mean_score", ascending=False).to_csv(DEST / "groups.csv")
    for col in ["group", "can_sha256"]:
        w = 1 / test.groupby(col).score.transform("size")
        print(col, test[col].nunique(), "weighted AP",
              average_precision_score(test.positive, test.score, sample_weight=w))


def plot():
    table = pd.read_csv(DEST / "validation.csv")
    table[["inputs", "model"]] = table.candidate.str.split(expand=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    colors = ["#778398", "#d58a28", "#00796b"]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    for color, name in zip(colors, ["Original", "Magnitude", "Signed"]):
        sub = table.loc[table.inputs == name].set_index("model").loc[["ET3","ET10","RF5","SVM"]]
        axes[0].plot(sub.index, sub.cv_ap, "o-", color=color, label=name, lw=2)
    axes[0].set(title="Five-fold grouped validation", ylabel="Mean average precision", ylim=(.73,.89))
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="lower left")
    shift = pd.read_csv(DEST / "shift.csv")
    for i, row in enumerate(shift.itertuples()):
        values = [row.pooled_oof_ap, row.adjusted_ap, row.test_ap]
        pos = np.arange(3) + (i-.5)*.36
        bars = axes[1].bar(pos, values, .34, label=row.candidate, color=colors[i*2])
        axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axes[1].set(xticks=range(3), xticklabels=["Pooled OOF", "Reweighted OOF", "Test"],
                title="AP at the observed and matched class rates", ylim=(0,1.06))
    axes[1].legend(frameon=False, ncol=2, fontsize=9)
    fig.savefig(DEST / "comparison.png", dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "evaluate"])
    MODELS.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True, parents=True)
    if parser.parse_args().stage == "select":
        train, added = dataset("Train")
        select(train, [c for c in added if c not in
                       {"torque_signed", "torque_spread", "angle_signed", "angle_spread"}])
    else:
        evaluate()
