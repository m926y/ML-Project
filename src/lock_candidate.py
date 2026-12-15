"""Lock a Train-only recipe and verify the fit without scoring Test."""
import hashlib
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.base import clone
from generalization import ROOT, MODELS, train_table
from experiment import plt, alert_threshold


def fit_candidate():
    spec=json.loads((ROOT/"candidate.json").read_text())
    train=train_table().drop_duplicates("can_sha256")
    assert hashlib.sha256(''.join(train.can_sha256).encode()).hexdigest()==spec["train_hash"]
    path=MODELS/"random_forest.joblib"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec["source_hash"]
    model=clone(joblib.load(path))
    model.set_params(randomforestclassifier__n_jobs=4)
    return model.fit(train[spec["columns"]],train.label.eq(2)),spec


if __name__=="__main__":
    table=pd.read_csv(ROOT/"summary.csv")
    results=table.pivot(index="model",columns="split",values="mean_ap")
    best=results.session.idxmax()
    assert best=="RF_unique"
    train=train_table().drop_duplicates("can_sha256")
    lock=json.loads((MODELS/"lock.json").read_text())
    oof=pd.read_csv(ROOT/"session_oof.csv",float_precision="round_trip")
    cut=alert_threshold(oof.label.eq(2).to_numpy(),oof[best].to_numpy())
    spec=dict(model=best, criterion="mean session AP over two-class sessions",
              columns=lock["columns"],source_hash=lock["sha256"],threshold=cut,
              fit_rows=len(train),train_hash=hashlib.sha256(''.join(train.can_sha256).encode()).hexdigest(),
              deduplicate="can_sha256",independent_test=False)
    (ROOT/"candidate.json").write_text(json.dumps(spec,indent=2))
    model,_=fit_candidate()
    assert np.isfinite(model.predict_proba(train[spec["columns"]].head())).all()
    print(len(train),cut,table.query("split=='session' and model=='RF_unique'").to_string(index=False))
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for ax,names,labels,title in [
        (axes[0],["RF","RF_leaf20","RF_depth8","RF_strong","RF_unique"],
         ["Original RF","Min. leaf 20","Max. depth 8","Combined limits","Deduplicated"],"Forest training changes"),
        (axes[1],["RF_mask","RF_fft","svm_signed_mask","svm_signed_fft"],
         ["RF + flag","RF + flag + FFT","SVM + flag","SVM + flag + FFT"],"Spectral features vs. availability flag")]:
        for j,(col,color) in enumerate([("session","#007970"),("date","#b35422")]):
            scores=results.loc[names,col]
            pos=np.arange(len(labels))+.25*(j-.5)
            ax.scatter(scores,pos,color=color,label="Session" if j==0 else "UTC date",s=36)
            for x,y in zip(scores,pos):
                ax.text(x+.003,y,f"{x:.3f}",va="center",fontsize=9,color=color)
        ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xlim=(.55,.65),xlabel="Mean held-out AP",title=title)
        ax.set_ylim(len(labels)-.4,-.6)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(ROOT/"ablation.png",dpi=130)
