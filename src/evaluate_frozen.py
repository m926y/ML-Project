"""One-pass retrospective evaluation. No fitting or threshold selection."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import confidence_model
import road_texture
import f1_mix
import mlp_ratio
from vision_audit import image_path
import soft_fusion
from experiment import metrics
from preprocess import DATA, OUT, overlap_flags, read_can
from vision_validate import ROOT, KEY, snapshot, sha



def audit(row):
    folder = DATA/"Test"/row.record
    path = folder/f"can_{row.frame:04d}.csv"
    if not (folder/f"frame_{row.frame:04d}.jpg").is_file() or sha(path)!=row.can_sha256:
        raise ValueError(path)
    err = read_can(path).LKA_error.mean()
    if not np.isclose(err,row.lka_error_mean) or (err>=.25)!=(row.label==2):
        raise ValueError("Inconsistent label")


def run(out):
    out.mkdir(parents=True)
    snapshot(out)
    paths = [confidence_model.MODEL, confidence_model.RIDGE_MODEL, f1_mix.MODEL,
             mlp_ratio.MODEL, road_texture.MODEL, OUT/"features.csv", ROOT/"v25/manifest.csv"]
    hashes = {str(p.relative_to(OUT.parent)):sha(p) for p in paths}
    (out/"hashes.json").write_text(json.dumps(hashes,indent=2))
    models = {p.stem:joblib.load(p) for p in paths if p.suffix==".joblib"}
    df,cols = soft_fusion.features("Test")
    train = pd.read_csv(ROOT/"v25/manifest.csv")
    if (len(df)!=473 or df.duplicated(KEY).any() or not df.split.eq("Test").all()
            or not df.label.isin([1,2]).all() or df.label.eq(2).sum()!=98
            or df.can_sha256.isin(train.can_sha256).any() or overlap_flags(train,df).any()
            or df.record.isin(train.record).any()):
        raise ValueError("Unexpected test manifest or overlap")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(audit,df.itertuples()))
    y = df.label.eq(2).to_numpy()
    predictions = df[KEY+["label","can_sha256"]].copy()
    rows = []

    def report(name,z,cuts):
        if not np.isfinite(z).all() or z.shape!=y.shape:
            raise ValueError(name)
        predictions[name] = z
        for policy,cut in cuts.items():
            r = metrics(y,z,cut)
            predictions[f"{name}_{policy}"] = z>=cut
            rows.append(dict(model=name,policy=policy,threshold=cut,**r,fpr=r["fp"]/375))

    confidence = models["confidence_mix"]
    base_scores = confidence_model.predict(confidence,df)
    report("confidence_mix",base_scores,{"budget15":confidence["cut"]})
    dual = models["ridge_mix"]
    if dual["configuration"]!="side_40" or dual["budget"]!=.2:
        raise ValueError("Unexpected dual kernel configuration")
    ridge_scores = confidence_model.predict(dual,df)
    pair_mix = models["f1_mix"]
    pair_scores = f1_mix.predict(pair_mix,base_scores,ridge_scores)
    report("f1_mix",pair_scores,{f"budget{pair_mix['limit']}":pair_mix["cut"]})
    ratio = models["mlp_ratio"]
    report("mlp_ratio",mlp_ratio.predict(ratio,confidence,dual,df),{"budget17":ratio["cut"]})
    images = df[KEY].copy()
    images["rgb_sha"] = [sha(image_path(row)) for row in images.itertuples()]
    if images.rgb_sha.isin(train.rgb_sha).any():
        raise ValueError("Train/Test image overlap")
    images.to_csv(out/"images.csv",index=False)
    paired = df.assign(rgb_sha=images.rgb_sha)
    texture = models["road_texture"]
    report("road_texture",road_texture.predict(texture,paired,pair_scores),
           {"budget17":texture["cut"]})
    if any(sha(p)!=hashes[str(p.relative_to(OUT.parent))] for p in paths):
        raise ValueError("Input files changed")
    table = pd.DataFrame(rows)
    predictions.to_csv(out/"predictions.csv",index=False)
    table.to_csv(out/"metrics.csv",index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT/"frozen_test")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(parser.parse_args().out)
