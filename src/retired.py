"""Load historical controls or rebuild them in memory using Train only."""
import json
import joblib


def existing(path):
    """Resolve historical reads without redirecting any new training writes."""
    archived = path.parent / "archive" / path.name
    return archived if not path.exists() and archived.is_file() else path


def load_control(path):
    path = existing(path)
    if path.exists():
        return joblib.load(path)
    from generalization import ROOT, train_table
    d = train_table()
    if path.name == "svm_signed.joblib":
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        spec = json.loads((ROOT / "svm_lock.json").read_text())
        pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), SVC(C=3, gamma=.15, class_weight="balanced"))
        pipe.fit(d[spec["columns"]], d.label.eq(2))
        return dict(pipeline=pipe, columns=spec["columns"], threshold=spec["threshold"],
                    cv_ap=spec["cv_ap"], score_method="decision_function")

    raise FileNotFoundError(path)
