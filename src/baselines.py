"""Rebuild the two reference classifiers from the preprocessed CAN windows."""
import argparse
import hashlib
import json
from io import StringIO
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from direction import BASE, MODELS, dataset, estimators
from experiment import SEED, alert_threshold, metrics, time_groups
from optimize import FEATURE_SETS


def train(folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / name for name in ("svm_original.joblib", "random_forest.joblib", "lock.json")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Choose an unused --output directory to avoid replacing existing models.")
    d, extra = dataset("Train", use_cache=False)
    y = d.label.eq(2).to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(d, y, time_groups(d)))
    for tr, va in folds:
        if set(d.can_sha256.iloc[tr]).intersection(d.can_sha256.iloc[va]):
            raise ValueError("Identical CAN windows found on both sides of a fold.")
    svm = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                        RobustScaler(), SVC(C=3, gamma=.15, class_weight="balanced"))
    forest = make_pipeline(SimpleImputer(strategy="median"), "passthrough", estimators()["RF5"])
    exclude = {"torque_signed", "torque_spread", "angle_signed", "angle_spread"}
    columns = BASE + [c for c in extra if c not in exclude]
    for pipeline, cols, method, path in [
        (svm, FEATURE_SETS["C+R+V"], "decision_function", paths[0]),
        (forest, columns, "predict_proba", paths[1]),
    ]:
        x = d[cols]
        # The historical forest was trained on the exported direction/train.csv.
        # Reproduce its numeric precision without depending on that local cache.
        if method == "predict_proba":
            x = pd.read_csv(StringIO(x.to_csv(index=False)))
        scores = cross_val_predict(pipeline, x, y, cv=folds, method=method)
        if method == "predict_proba":
            scores = scores[:, 1]
        threshold = alert_threshold(y, scores)
        pipeline.fit(x, y)
        if method == "decision_function":
            joblib.dump(dict(pipeline=pipeline, columns=cols, threshold=threshold,
                             score_method=method), path, compress=3)
        else:
            joblib.dump(pipeline, path, compress=3)
            spec = dict(candidate="Signed RF5", columns=cols, absolute=[], method=method,
                        threshold=threshold, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            paths[2].write_text(json.dumps(spec, indent=2), encoding="utf-8")
        print(path.name, len(cols), threshold, flush=True)


def evaluate(folder):
    test, _ = dataset("Test", use_cache=False)
    y = test.label.eq(2).to_numpy()
    svm = joblib.load(folder / "svm_original.joblib")
    lock = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
    path = folder / "random_forest.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock["sha256"]:
        raise ValueError("Forest and lock.json do not match.")
    forest = joblib.load(path)
    results = {}
    for name, scores, threshold in [
        ("svm", svm["pipeline"].decision_function(test[svm["columns"]]), svm["threshold"]),
        ("forest", forest.predict_proba(test[lock["columns"]])[:, 1], lock["threshold"]),
    ]:
        results[name] = metrics(y, scores, threshold)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--output", type=Path, default=MODELS)
    args = parser.parse_args()
    (train if args.stage == "train" else evaluate)(args.output)
