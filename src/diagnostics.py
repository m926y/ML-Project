"""Post-hoc breakdown of saved predictions without refitting or changing cutoffs."""
from retired import load_control
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from generalization import KEY, ROOT, OUT, MODELS, DEST, time_groups

d=pd.read_csv(OUT/"optimization/features.csv")
train=d[d.split.eq("Train")]
test=d[d.split.eq("Test")].reset_index(drop=True)
bundle=load_control(MODELS/"svm_signed.joblib")
scaler=bundle["pipeline"].steps[1][1]
i=bundle["columns"].index("op_lanes_visible")
z=(test.op_lanes_visible-scaler.mean_[i])/scaler.scale_[i]
print(train.op_lanes_visible.value_counts().head(),test.op_lanes_visible.value_counts().head(),z.describe())
print("gamma",bundle["pipeline"].steps[-1][1]._gamma, "support range",bundle["pipeline"].steps[-1][1].support_vectors_[:,i].min(),bundle["pipeline"].steps[-1][1].support_vectors_[:,i].max())
print("train duplicates",train.can_sha256.nunique())
test["visible"]=test.op_lanes_visible.ge(.99)
test["single"]=test.raw_rows.eq(1)
test["group"]=time_groups(test)
rows=[]
for name,path in [("RF",DEST/"test_predictions.csv"),("original",OUT/"optimization/test_predictions.csv"),("signed",ROOT/"svm_predictions.csv")]:
    pred=pd.read_csv(path).rename(columns={"rbf_svm_score":"score","rbf_svm_label":"predicted"})
    df=test.merge(pred[KEY+["score","predicted"]],on=KEY,validate="one_to_one")
    assert len(df)==len(test)
    df["alarm"]=df.predicted.eq(2)
    df["y"]=df.label.eq(2)
    for key in ["visible","single","group"]:
        for value,g in df.groupby(key):
            rows.append(dict(model=name,key=key,value=value,n=len(g),pos=g.y.sum(),alarms=g.alarm.sum(),
                             tp=(g.y & g.alarm).sum(),fp=(~g.y & g.alarm).sum(),
                             ap=average_precision_score(g.y,g.score) if g.y.nunique()==2 else np.nan,
                             score=g.score.mean(),sd=g.score.std()))
    for key in ["group","can_sha256"]:
        print(name,key,average_precision_score(df.y,df.score,sample_weight=1/df.groupby(key).score.transform("size")))
table=pd.DataFrame(rows)
table.to_csv(ROOT/"diagnostics.csv",index=False)
print(table[table.key!="group"].round(4).to_string(index=False))
