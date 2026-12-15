"""Frozen SVM evaluation and train-only spectral ablation."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from retired import load_control
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from direction import DEST, MODELS, DATA, OUT, dataset, metrics, time_groups, clip_bootstrap

ROOT = OUT / "generalization"
KEY = ["record", "frame", "label"]


def train_table():
    p = DEST / "train.csv"
    d = pd.read_csv(p) if p.exists() else dataset("Train")[0]
    assert d.split.eq("Train").all() and d.use_in_training.all()
    return d


def spectrum(row):
    if row.span_s < 2 or row.raw_rows < 128:
        return {}
    raw = pd.read_csv(DATA / "Train" / row.record / f"can_{row.frame:04d}.csv",
                      usecols=["Time", "op_state_steer_torque", "rcm_yaw_rate",
                               "op_curvature_desired", "op_curvature_actual"], dtype=float)
    t = raw.Time.to_numpy()
    if not (np.diff(t) > 0).all() or np.diff(t).max() > .1:
        return {}
    times = np.linspace(t[0], t[-1], len(t))
    freq = np.fft.rfftfreq(len(t), times[1] - times[0])
    features = {}
    for name, signal in [('torque',raw.op_state_steer_torque), ('yaw',raw.rcm_yaw_rate),
                         ('gap',raw.op_curvature_desired - raw.op_curvature_actual)]:
        x = np.interp(times, t, signal)
        power = abs(np.fft.rfft((x-x.mean()) * np.hanning(len(t))))**2
        for lo,hi in [(0,1),(1,3),(3,10)]:
            features[f"fft_{name}_{hi}"] = power[(freq>lo)&(freq<=hi)].sum() / max(power[1:].sum(),1e-30)
    return features


def frozen():
    path = MODELS / "svm_signed.joblib"
    model = load_control(path)
    if path.exists():
        lock = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    threshold=model["threshold"], cv_ap=model["cv_ap"], columns=model["columns"])
        (ROOT / "svm_lock.json").write_text(json.dumps(lock,indent=2))
    test = dataset("Test")[0]
    scores = model["pipeline"].decision_function(test[model["columns"]])
    y = test.label.eq(2).to_numpy()
    threshold = model["threshold"]
    report = metrics(y, scores, threshold)
    report["ci"] = clip_bootstrap(test,y,scores,threshold)
    (ROOT / "svm_test.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    test[KEY].assign(score=scores,predicted=np.where(scores>=threshold,2,1)).to_csv(
        ROOT / "svm_predictions.csv",index=False)


def fft_train():
    d = train_table()
    with ThreadPoolExecutor(4) as pool:
        features = pd.DataFrame(list(pool.map(spectrum,d.itertuples())))
    print(features.notna().sum(),flush=True)
    d[KEY].join(features).to_csv(ROOT / "fft.csv",index=False)


if __name__ == "__main__":
    import sys
    ROOT.mkdir(exist_ok=True)
    {"test":frozen,"fft":fft_train}[sys.argv[1]]()
