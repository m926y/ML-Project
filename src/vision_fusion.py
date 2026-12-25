"""Select one RGB weight per outer fold using only inner C results."""
import argparse
import pandas as pd
import numpy as np
from vision_validate import ROOT, snapshot, evaluate, thresholds, KEY

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--road", action="store_true")
    args = parser.parse_args()
    can, rgb = ROOT / "v25", ROOT / ("v28_rgb" if args.road else "v26")
    out = ROOT / ("v28" if args.road else "v27")
    out.mkdir()
    snapshot(out)
    a, b = [pd.read_csv(p / "outer.csv", float_precision="round_trip") for p in (can, rgb)]
    keys = KEY + ["date","session","label"]
    pd.testing.assert_frame_equal(a[keys], b[keys])
    if not (can / "manifest.csv").exists():
        raise ValueError("Missing audit")
    search, inner, outer = [], {}, {}
    for day in a.date.unique():
        x, z = [pd.read_csv(p / f"{day}.csv", float_precision="round_trip").set_index("index")
                for p in (can, rgb)]
        mask = a.date.eq(day)
        for data in (x,z):
            pd.testing.assert_index_equal(data.index, a.index[~mask], check_names=False)
        y = a.label[~mask].eq(2).to_numpy()
        best = None
        for w in (0., .1, .25, .5):
            s = (1-w)*x.score + w*z.score
            cut = thresholds(y, s.to_numpy())["C"]
            p = s.to_numpy() >= cut
            tp, fp = (p & y).sum(), (p & ~y).sum()
            search.append([day, w, cut, tp, fp])
            rank = (tp, -fp, -w)
            if best is None or rank > best:
                best = rank
                inner[day] = s
                outer[day] = (1-w)*a.score + w*b.score
    grid = pd.DataFrame(search, columns=["day","weight","cut","tp","fp"])
    grid.to_csv(out / "search.csv", index=False)
    print(grid)
    def predict(tr, va, name):
        day, fold = name.split("_")
        return (outer if fold == "refit" else inner)[day].loc[a.index[va]].to_numpy()
    evaluate(a[keys].copy(), predict, out)
