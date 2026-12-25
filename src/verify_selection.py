"""Verify the published four models against the frozen evaluation."""
import hashlib
import json

import select_models as catalog


def verify():
    root = catalog.ROOT
    path = catalog.MODELS/"selected.json"
    active = json.loads(path.read_text(encoding="utf-8"))
    source = root/active["source"]
    catalog.SOURCE = source
    new = {m["model"]:m for m in active["models"]}
    assert set(new) == set(catalog.SELECTION)
    for path,digest in active["sha256"].items():
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest

    def rows(folder,name):
        import csv
        with (folder/name).open(encoding="utf-8-sig",newline="") as stream:
            return list(csv.DictReader(stream))

    full = {(r["model"],r["policy"]):r for r in rows(source,"metrics.csv")}
    table = rows(catalog.TARGET,"metrics.csv")
    assert len(table) == 4
    assert [r["model"] for r in table] == [r["model"] for r in catalog.top_four(full)]
    for row,spec in zip(table,active["models"],strict=True):
        key = spec["model"],spec["policy"]
        assert key == (row["model"], row["policy"])
        assert row==dict(role=spec["role"],**full[key])
        assert spec["threshold"]==float(row["threshold"])
    report = catalog.render(table,active["models"])
    assert report==catalog.SUMMARY.read_text(encoding="utf-8-sig")
    frames = rows(catalog.TARGET,"predictions.csv")
    assert len(frames)==473
    for row, raw in zip(frames, rows(source,"predictions.csv"), strict=True):
        assert len(row) == 12
        assert all(row[k]==raw[k] for k in row)
        for name,spec in new.items():
            assert row[name+"_"+spec["policy"]]==str(float(row[name])>=spec["threshold"])
    print("Verified 4 models,",len(frames),"frames,",len(active["sha256"]),"hashes")


if __name__=="__main__":
    verify()
