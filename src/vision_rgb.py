"""Frozen RGB baseline on the exact v25 split."""
import argparse
import csv
import random
import time

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torchvision.models import resnet18
from vision_audit import KEY, image_path, sha
from vision_validate import ROOT, snapshot, evaluate


@torch.inference_mode()
def extract(df, path, road=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = resnet18()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    normalize = torchvision.transforms.Normalize([.485,.456,.406], [.229,.224,.225])
    vectors = []
    for start in range(0, len(df), 64):
        batch = []
        for row in df.iloc[start:start+64].itertuples():
            file = image_path(row)
            if sha(file) != row.rgb_sha:
                raise ValueError("Image changed")
            with Image.open(file) as im:
                if road:
                    im = im.crop((im.width//10, int(.43*im.height), im.width*9//10, im.height))
                rgb = ImageOps.pad(im.convert("RGB"), (224,224), color=(124,116,104))
                batch.append(torchvision.transforms.functional.to_tensor(rgb))
        vectors.append(net(normalize(torch.stack(batch).to(device))).cpu().numpy())
    return np.vstack(vectors).astype(float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--road", action="store_true")
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    path = ROOT / "resnet18-f37072fd.pth"
    digest = sha(path)
    if digest != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
        raise ValueError("Invalid pretrained weights")
    df = pd.read_csv(ROOT / "v25/manifest.csv")
    baseline = pd.read_csv(ROOT / "v25/outer.csv")
    pd.testing.assert_frame_equal(df[KEY+["date","session"]], baseline[KEY+["date","session"]])
    df["label"] = baseline.label
    if df.duplicated(KEY).any() or not df.split.eq("Train").all():
        raise ValueError("Invalid training manifest")
    for col in ("rgb_sha", "can_sha256", "record"):
        if df.groupby(col).session.nunique().max() > 1:
            raise ValueError(f"Cross-session {col}")
    out = ROOT / ("v28_rgb" if args.road else "v26")
    out.mkdir()
    snapshot(out)
    (out / "weights.txt").write_text(f"{torchvision.__version__} {digest}")
    torch.set_num_threads(1)
    with threadpool_limits(1), (out / "fits.csv").open("x", newline="") as f:
        log = csv.writer(f)
        log.writerow(["fold","train","val","iterations","seconds"])
        X = extract(df, path, args.road)
        if not np.isfinite(X).all():
            raise ValueError("Invalid features")
        def predict(tr, va, name):
            start = time.perf_counter()
            clf = LogisticRegression(C=1, max_iter=2000, random_state=42)
            clf.fit(X[tr], df.label[tr])
            if clf.n_iter_[0] >= clf.max_iter:
                raise ValueError("Not converged")
            log.writerow([name, tr.sum(), va.sum(), clf.n_iter_[0], time.perf_counter()-start])
            return clf.predict_proba(X[va])[:,1]
        evaluate(df, predict, out)
