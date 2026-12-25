"""Audit RGB pairing before grouped LKA validation."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from preprocess import DATA, OUT
from alarm_policy import splits

KEY = ["split", "record", "frame"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_path(row):
    return DATA / row.split / row.record / f"frame_{row.frame:04d}.jpg"


def inspect(row):
    path = image_path(row)
    digest = sha(path)
    if row.split == "Test":
        return digest, None, None
    if sha(path.with_name(f"can_{row.frame:04d}.csv")) != row.can_sha256:
        raise ValueError(f"CAN changed: {path}")
    with Image.open(path) as im:
        im.load()
        small = np.asarray(im.convert("L").resize((17, 16)))
        bits = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
        return digest, bits, str(im.size)


def audit(out):
    rows = pd.read_csv(OUT / "features.csv", usecols=KEY + [
        "can_sha256", "wall_start", "wall_end", "use_in_training"])
    rows = rows[rows.use_in_training | rows.split.eq("Test")].copy()
    if rows.duplicated(KEY).any():
        raise ValueError("Duplicate frame key")
    with ThreadPoolExecutor(6) as pool:
        rows[["rgb_sha", "dhash", "size"]] = list(pool.map(inspect, rows.itertuples()))
    tr = rows[rows.use_in_training].copy().reset_index(drop=True)
    groups = splits(tr)
    for name, vals in groups.items():
        tr[name] = vals
    rows["group_id"] = "Test"
    rows.loc[rows.use_in_training, "group_id"] = list(map(str, groups["session"]))
    for k in ("can_sha256", "rgb_sha", "record"):
        if rows.groupby(k).group_id.nunique().max() > 1 or tr.groupby(k).date.nunique().max() > 1:
            raise ValueError(f"Cross-fold duplicate: {k}")
    if rows[["wall_start","wall_end"]].isna().any().any():
        raise ValueError("Missing clock")
    end = -np.inf
    for r in rows.sort_values("wall_start").itertuples():
        if r.wall_start <= end and group != r.group_id:
            raise ValueError("Time overlap")
        end, group = max(r.wall_end, end), r.group_id
    if tr.groupby("session").date.nunique().max() > 1:
        raise ValueError("Session spans days")
    hashes = [int(s, 16) for s in tr.dhash]
    pairs = [(i, j) for i, h in enumerate(hashes) for j in range(i)
             if (h ^ hashes[j]).bit_count() <= 8 and groups["session"][i] != groups["session"][j]]
    if pairs:
        raise ValueError(f"Review near duplicates {pairs[:10]}")
    tr.to_csv(out / "manifest.csv", index=False)
    print(tr.groupby(["date", "size"]).size(), tr.session.nunique(), sha(out / "manifest.csv"))
    sheet = Image.new("RGB", (640, 540))
    for i, (_, part) in enumerate(tr.sort_values("wall_start").groupby("date")):
        for j, row in enumerate((part.iloc[0], part.iloc[-1])):
            with Image.open(image_path(row)) as im:
                sheet.paste(ImageOps.pad(im, (320, 180)), (320*j, 180*i))
    sheet.save(out / "examples.jpg")


if __name__ == "__main__":
    out = OUT / "vision" / "v25"
    out.mkdir(parents=True, exist_ok=False)
    audit(out)
