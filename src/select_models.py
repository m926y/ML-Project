"""Export the curated model catalog from the frozen results, without fitting."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/test_texture61"
SUMMARY = ROOT / "reports/model_summary.md"
TARGET = ROOT / "results/selected"
MODELS = ROOT / "models"
SELECTION = {
    "road_texture": ("图像与 CAN 融合", "road_texture", ["road_texture", "f1_mix", "confidence_mix", "ridge_mix"]),
    "f1_mix": ("纯 CAN 融合", "f1_mix", ["f1_mix", "confidence_mix", "ridge_mix"]),
    "mlp_ratio": ("20% MLP 融合", "mlp_ratio", ["mlp_ratio", "confidence_mix", "ridge_mix"]),
    "confidence_mix": ("置信度加权核岭融合", "confidence_model", ["confidence_mix"]),
}


def top_four(metrics):
    ranked = sorted(metrics.values(), key=lambda r: (-float(r["f1"]), -float(r["ap"]), r["model"]))
    best = {}
    for row in ranked:
        best.setdefault(row["model"], row)
    top = list(best.values())[:4]
    if len(top) != 4 or {r["model"] for r in top} != set(SELECTION):
        raise ValueError("Ranking changed. Review dependencies and summary before publishing.")
    return top


def render(table, models):
    lines = SUMMARY.read_text(encoding="utf-8-sig").splitlines()
    start = lines.index("<!-- metrics -->") + 1
    end = lines.index("<!-- /metrics -->")
    rows = ["| 模型 | F1 | 精确率 | 召回率 | 误报率 | 误报 / 漏报 | AP | ROC AUC | 阈值 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r, spec in zip(table, models, strict=True):
        name = r["model"]
        script = SELECTION[name][1]
        rows.append(f"| [{name}](../src/{script}.py) | {float(r['f1']):.4f} | "
                    f"{float(r['precision']):.2%} | {float(r['recall']):.2%} | {float(r['fpr']):.2%} | "
                    f"{r['fp']} / {r['fn']} | {float(r['ap']):.4f} | {float(r['roc_auc']):.4f} | "
                    f"{spec['threshold']:.6f} |")
    lines[start:end] = rows
    return "\n".join(lines)+"\n"


def read_csv(name):
    with (SOURCE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    global SOURCE
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--refresh",action="store_true")
    args = parser.parse_args()
    SOURCE = args.source.resolve()
    hashes = {k.replace(chr(92),"/"):v for k,v in
              json.loads((SOURCE/"hashes.json").read_text()).items()}
    metrics = {(r["model"],r["policy"]):r for r in read_csv("metrics.csv")}
    frames = read_csv("predictions.csv")
    if len(frames)!=473 or len({(r["record"],r["frame"]) for r in frames})!=473:
        raise ValueError("Unexpected frame keys")
    table, models = [], []
    columns = ["split","record","frame","label"]
    for row in top_four(metrics):
        name, policy = row["model"], row["policy"]
        role, _, deps = SELECTION[name]
        cut = float(row["threshold"])
        alarm = f"{name}_{policy}"
        columns.extend([name,alarm])
        counts = dict(tp=0,tn=0,fp=0,fn=0)
        for r in frames:
            p = float(r[name]) >= cut
            if str(p)!=r[alarm]:
                raise ValueError(alarm)
            counts[("t" if p==(r["label"]=="2") else "f")+("p" if p else "n")] += 1
        if any(int(row[k])!=v for k,v in counts.items()):
            raise ValueError(name)
        spec = dict(model=name,policy=policy,role=role,threshold=cut,
                    weights=[f"models/candidates/{d}.joblib" for d in deps])
        models.append(spec)
        table.append(dict(role=role,**row))
    files = sorted({p for s in models for p in s["weights"]})
    for file in files:
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest() != hashes[file]:
            raise ValueError(f"Frozen dependency changed: {file}")
    catalog = dict(models=models,sha256={k:hashes[k] for k in files},source=SOURCE.relative_to(ROOT).as_posix())
    path = MODELS/"selected.json"
    if not args.refresh and (path.exists() or TARGET.exists()):
        raise FileExistsError("Selected outputs already exist")
    report = render(table, models)
    TARGET.mkdir(exist_ok=True)
    outputs = [TARGET/"metrics.csv",TARGET/"predictions.csv",path,SUMMARY]
    with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
        stage = Path(tmp)
        write_csv(stage/"metrics.csv",table)
        write_csv(stage/"predictions.csv",[{k:r[k] for k in columns} for r in frames])
        (stage/path.name).write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding="utf-8")
        (stage/SUMMARY.name).write_text(report,encoding="utf-8-sig")
        if args.refresh:
            backup = Path(tempfile.mkdtemp(prefix="previous_selection_", dir=SOURCE))
            for dest in outputs:
                shutil.copy2(dest,backup/dest.name)
        try:
            for dest in outputs:
                (stage/dest.name).replace(dest)
        except OSError:
            if args.refresh:
                for dest in outputs:
                    shutil.copy2(backup/dest.name,dest)
            raise
    print(len(models),"models,",len(frames),"windows")


if __name__ == "__main__":
    main()
