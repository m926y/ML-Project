"""Test model sensitivity to the visibility coordinate on training inputs only."""
import json
import numpy as np
import pandas as pd
from retired import load_control
import joblib
from generalization import train_table, MODELS, ROOT

d=train_table()
flag='op_lanes_visible'
print(d.groupby(flag).label.agg(['size','sum','mean']))
d=d[d[flag]==0].copy()
rows=[]
for name in ['random_forest','svm_original','svm_signed']:
    obj=load_control(MODELS/(name+'.joblib'))
    if name=='random_forest':
        b=json.loads((MODELS/'lock.json').read_text())
        def score(x):
            return obj.predict_proba(x)[:,1]
        print('RF flag importance',obj.steps[-1][1].feature_importances_[b['columns'].index(flag)])
    else:
        b=obj
        def score(x):
            return b['pipeline'].decision_function(x)
    x=d[b['columns']].copy()
    s0=score(x)
    x[flag]=1.
    s1=score(x)
    t=b['threshold']
    rows.append(dict(model=name,n=len(d),before=int((s0>=t).sum()),after=int((s1>=t).sum()),
                     flipped=int(((s0>=t)!=(s1>=t)).sum()),mean_abs_change=np.abs(s0-s1).mean()))
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(ROOT/'sensitivity.csv',index=False)
