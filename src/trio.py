"""Reconstruct the hard-label MLP and equal-weight MLP/CNN/GRU comparison."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from alarm_policy import folds, splits, thresholds
from direction import DATA, MODELS, RAW
from experiment import metrics
from soft_fusion import components, features, fit


def sequences(frame):
    out = []
    for r in frame.itertuples():
        path = DATA / r.split / r.record / f"can_{r.frame:04d}.csv"
        raw = pd.read_csv(path, usecols=["Time", *RAW], dtype=float)
        raw = raw.sort_values("Time").drop_duplicates("Time")
        t = raw.Time.to_numpy()
        grid = np.linspace(t[0], t[-1], 48)
        x = raw[RAW].to_numpy().T
        v, desired, actual, _, _, _, _, left, right, ll, rr = x
        gap = desired - actual
        signals = [*x, gap, v*gap, v*v*gap, ll-rr, left-right]
        out.append([np.interp(grid, t, s) for s in signals])
    seq = np.array(out)
    if not np.isfinite(seq).all():
        raise ValueError("Non-finite sequence")
    return seq


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.GRU(16, 32, batch_first=True)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        return self.fc(self.r(x.transpose(1, 2))[1][-1])


def network(kind):
    if kind == "gru":
        return GRU()
    return nn.Sequential(nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
                         nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
                         nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1))


def train_sequence(x, y, kind, seed):
    torch.manual_seed(seed)
    model = network(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((~y).sum()/y.sum()))
    target = torch.tensor(y, dtype=torch.float32)
    for _ in range(20):
        for i in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss(model(x[i]).flatten(), target[i]).backward()
            opt.step()
    return model.state_dict()


def train_models(frame, cols, seq):
    torch.set_num_threads(1)
    hard = fit(frame, cols, softness=0)
    torch.set_num_threads(2)
    mu = seq.mean((0, 2), keepdims=True)
    sd = seq.std((0, 2), keepdims=True).clip(1e-9)
    x = torch.Tensor((seq-mu)/sd)
    y = frame.label.eq(2).to_numpy()
    states = {k: [train_sequence(x, y, k, seed) for seed in (42, 137)]
              for k in ("cnn", "gru")}
    return dict(hard=hard, mu=mu, sd=sd, states=states)


@torch.no_grad()
def predict(bundle, frame, seq):
    torch.set_num_threads(1)
    hard = components(bundle["hard"], frame)[1]
    torch.set_num_threads(2)
    x = torch.Tensor((seq-bundle["mu"])/bundle["sd"])
    scores = {}
    for kind, states in bundle["states"].items():
        outputs = []
        for state in states:
            model = network(kind)
            model.load_state_dict(state)
            outputs.append(model.eval()(x).flatten().sigmoid().numpy())
        scores[kind] = np.mean(outputs, axis=0)
    return dict(hard=hard, trio=(hard+scores["cnn"]+scores["gru"])/3)


def train(frame, cols, seq, path, oof=None):
    if oof is None:
        oof = {k: np.empty(len(frame), dtype=np.float32) for k in ("hard", "trio")}
        for mask in folds(frame, splits(frame)["session"]):
            model = train_models(frame[~mask], cols, seq[~mask])
            for k, z in predict(model, frame[mask], seq[mask]).items():
                oof[k][mask] = z
    bundle = train_models(frame, cols, seq)
    bundle["cuts"] = {k: thresholds(frame.label.eq(2).to_numpy(), z) for k, z in oof.items()}
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as handle:
        joblib.dump(bundle, handle, compress=3)


def evaluate(path):
    bundle = joblib.load(path)
    frame, _ = features("Test")
    for k, z in predict(bundle, frame, sequences(frame)).items():
        for policy, cut in bundle["cuts"][k].items():
            print(k, policy, cut, metrics(frame.label.eq(2).to_numpy(), z, cut))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--model", type=Path, default=MODELS / "trio12.joblib")
    args = parser.parse_args()
    if args.stage == "evaluate":
        evaluate(args.model)
    else:
        if args.model.exists():
            parser.error("Use an unused --model path")
        frame, cols = features("Train")
        train(frame, cols, sequences(frame), args.model)
