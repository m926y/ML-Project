"""Blocked validation on Train. No candidate is fitted to Test here."""
import json
from retired import load_control
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from generalization import ROOT, MODELS, KEY, train_table, time_groups
from experiment import alert_threshold, metrics


def groups(d):
    order = d.sort_values("wall_start")
    sessions = (order.wall_start - order.wall_end.cummax().shift() > 1800).cumsum()
    days = pd.to_datetime(d.wall_start, unit="s", utc=True).dt.date
    for group in [sessions.reindex(d.index),days]:
        assert group.groupby(time_groups(d)).nunique().max() == 1
        assert group.groupby(d.can_sha256).nunique().max() == 1
    return {"session":sessions.reindex(d.index), "date":days}


def run():
    d = train_table().merge(pd.read_csv(ROOT/"fft.csv"), on=KEY, validate="one_to_one")
    assert len(d) == len(train_table())
    fft = d.filter(regex="^fft_").columns.tolist()
    assert len(fft)==9
    d["usable"] = d[fft].notna().all(axis=1).astype(int)
    y = d.label.eq(2).to_numpy()
    rf = joblib.load(MODELS/"random_forest.joblib")
    rf.set_params(randomforestclassifier__n_jobs=4)
    cols = json.loads((MODELS/"lock.json").read_text())["columns"]
    models = {"RF":(rf,cols)}
    for name,params in {"RF_leaf20":dict(min_samples_leaf=20),
                        "RF_depth8":dict(max_depth=8),
                        "RF_strong":dict(max_depth=6,min_samples_leaf=20,max_samples=.7)}.items():
        models[name] = (clone(rf).set_params(**{"randomforestclassifier__"+k:v for k,v in params.items()}),cols)
    models["RF_unique"] = (rf,cols)
    for name in ["svm_original","svm_signed"]:
        b = load_control(MODELS/(name+".joblib"))
        models[name] = (b["pipeline"],b["columns"])
    for name in ["RF","svm_signed"]:
        pipe,c = models[name]
        models[name+"_mask"] = (pipe,c+["usable"])
        models[name+"_fft"] = (pipe,c+["usable"]+fft)
        models[name+"_no_flag"] = (pipe,[k for k in c if k!="op_lanes_visible"])
    output,details = [],[]
    for split,g in groups(d).items():
        predictions = d[KEY].assign(group=g,usable=d.usable)
        for name,(pipe,columns) in models.items():
            scores = np.zeros(len(d))
            for group in sorted(g.unique()):
                tr = d.index[g!=group]
                v = d.index[g==group]
                if name=="RF_unique":
                    tr=d.loc[tr].drop_duplicates("can_sha256").index
                model=clone(pipe).fit(d.loc[tr,columns],y[tr])
                def predict(idx):
                    x=d.loc[idx,columns]
                    return model.predict_proba(x)[:,1] if name.startswith("RF") else model.decision_function(x)
                scores[v]=predict(v)
                valid=v[d.usable.iloc[v].to_numpy()==1]
                def ap(idx):
                    return average_precision_score(y[idx],scores[idx]) if np.unique(y[idx]).size==2 else np.nan
                details.append(dict(split=split,model=name,group=group,n=len(v),prevalence=y[v].mean(),
                                    ap=ap(v),usable_ap=ap(valid),train_ap=average_precision_score(y[tr],predict(tr))))
            predictions[name]=scores
            threshold=alert_threshold(y,scores)
            sub=pd.DataFrame(details[-g.nunique():])
            output.append(dict(split=split,model=name,mean_ap=sub.ap.mean(),mean_usable=sub.usable_ap.mean(),
                               train_ap=sub.train_ap.mean(),threshold=threshold,**metrics(y,scores,threshold)))
            pd.DataFrame(output).to_csv(ROOT/"summary.csv",index=False)
            pd.DataFrame(details).to_csv(ROOT/"folds.csv",index=False)
            predictions.to_csv(ROOT/f"{split}_oof.csv",index=False)
            print(split,name,round(sub.ap.mean(),4),round(output[-1]["ap"],4),flush=True)


if __name__=="__main__":
    run()
