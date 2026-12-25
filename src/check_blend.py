"""Apply the predeclared recall, stability and FPR checks to the paired runs."""
import pandas as pd
from check_study import ROOT, read


def compare(folder,baseline="w16"):
    summary = read(folder/"summary.csv")
    d = read(folder/"metrics.csv")
    d = d[(d.policy=="budget") & (d.day!="all")]
    rows = []
    for budget in sorted(summary.budget.unique()):
        all_s = summary[summary.budget==budget]
        for ensemble in (True, False):
            s = all_s[all_s.seed.eq("ensemble")==ensemble]
            g = s.groupby("name")[["recall","worst","fpr","f1","peak","fp","fn"]].mean()
            h = d[(d.budget==budget) & (d.seed.eq("ensemble")==ensemble)]
            by_day = h.groupby(["name","day"]).recall.mean().unstack()
            g["better"] = (by_day > by_day.loc[baseline]).sum(axis=1)
            g["pass"] = ((g.recall>g.loc[baseline,"recall"]) &
                         (g.worst>=g.loc[baseline,"worst"]) &
                         (g.fpr<=budget/100) & (g.better>=2))
            if ensemble and budget==15:
                g["pass"] &= g.peak<=.2
            rows.append(g.assign(budget=budget,ensemble=ensemble).reset_index())
    comparison = pd.concat(rows,ignore_index=True)
    comparison["paired_pass"] = comparison.groupby(["budget","name"])["pass"].transform("all")
    comparison.to_csv(folder/"screen.csv",index=False,mode="x")
    print(comparison[comparison.paired_pass | (comparison.name==baseline)].round(4).to_string(index=False))
    return comparison


if __name__=="__main__":
    compare(ROOT/"v46")
