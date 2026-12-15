"""Recheck the historical SVM on grouped Train folds only."""
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from experiment import alert_threshold
from sklearn.model_selection import cross_val_predict
from direction import DEST, MODELS, dataset, time_groups
from optimize import FEATURE_SETS


def main():
    cache = DEST / "train.csv"
    if cache.exists():
        train = pd.read_csv(cache)
        added = train.loc[:, "lane_low":"lane_diff_spread"].columns
    else:
        train, added = dataset("Train")
    extra = [c for c in added if c not in
             {"torque_signed", "torque_spread", "angle_signed", "angle_spread"}]
    keys = ["record", "frame", "label"]
    folds = pd.read_csv(DEST / "oof.csv", usecols=keys + ["fold"])
    d = train.merge(folds, on=keys, how="left", validate="one_to_one")
    assert len(d) == len(folds) and d.fold.notna().all() and d.split.eq("Train").all()
    assert d.groupby(time_groups(d)).fold.nunique().max() == 1
    assert d.groupby("can_sha256").fold.nunique().max() == 1
    cv = [(np.flatnonzero(d.fold != k), np.flatnonzero(d.fold == k))
          for k in sorted(d.fold.unique())]
    rows = []
    for variant in ["Original", "Magnitude", "Signed"]:
        x = d[FEATURE_SETS["C+R+V"]].copy()
        if variant != "Original":
            x[extra] = d[extra].abs() if variant == "Magnitude" else d[extra]
        pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RobustScaler(), SVC(class_weight="balanced"))
        grid = {"svc__C": [3], "svc__gamma": [0.15]}
        if variant == "Signed":
            grid = {"robustscaler": [RobustScaler(), StandardScaler()],
                    "svc__C": [0.3, 3, 15], "svc__gamma": ["scale", 0.01, 0.03, 0.15]}
        search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv,
                              n_jobs=4, refit=False, error_score="raise")
        search.fit(x, d.label.eq(2))
        r = search.cv_results_
        for i, p in enumerate(r["params"]):
            rows.append(dict(features=variant, scaler=type(p.get("robustscaler", RobustScaler())).__name__,
                             C=p["svc__C"], gamma=p["svc__gamma"], ap=r["mean_test_score"][i],
                             sd=r["std_test_score"][i],
                             **{f"fold_{k+1}": r[f"split{k}_test_score"][i] for k in range(len(cv))}))
        table = pd.DataFrame(rows)
        table.to_csv(DEST / "svm_cv.csv", index=False)
        print(table.tail(1).to_string(index=False), flush=True)
    assert np.isclose(rows[0]["ap"], .7947304627288498)
    print(table.loc[(table.C == 3) & (table.gamma == 0.15)].to_string(index=False))
    print(table.nlargest(4, "ap").to_string(index=False))
    # Only the signed grid is in scope for this challenger.
    pipe.set_params(**search.best_params_)
    y = d.label.eq(2).to_numpy()
    scores = cross_val_predict(pipe, x, y, cv=cv, method="decision_function", n_jobs=4)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(dict(pipeline=pipe.fit(x, y), columns=list(x.columns),
                     threshold=alert_threshold(y, scores), score_method="decision_function",
                     cv_ap=search.best_score_), MODELS / "svm_signed.joblib", compress=3)


if __name__ == "__main__":
    main()
