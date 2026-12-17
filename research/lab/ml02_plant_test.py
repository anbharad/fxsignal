# Plant test: replace labels with a known weak signal + noise; the walk-forward pipeline should recover the planted AUC.
import numpy as np, pandas as pd, sys
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
X=pd.read_parquet('reports/ml02/ml02_dataset.parquet')
FEATS=["dCB","d2Y","dINF","dRSK","dPOS","dS1","dS5","dS20","risk_on","risk_off"]
rng=np.random.default_rng(1)
z=0.25*X.dCB/2+0.25*X.dS20+0.15*X.dRSK*X.risk_off   # planted (incl. an interaction only trees capture well)
for noise in (1.0,):
    X['ys']=(z+rng.normal(0,noise,len(X))>0).astype(int)
    days=pd.DatetimeIndex(sorted(X.date.unique()))
    for name,make in [("logit",lambda: make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000))),
                      ("lgbm",lambda: LGBMClassifier(n_estimators=200,learning_rate=0.05,max_depth=3,num_leaves=7,min_child_samples=200,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,verbose=-1))]:
        p=pd.Series(np.nan,index=X.index)
        for yr in range(2016,2021):
            cut=days[days<pd.Timestamp(f"{yr}-01-01")][-11]; tr=X[X.date<=cut]; te=X[X.year==yr]
            m=make().fit(tr[FEATS],tr.ys); p.loc[te.index]=m.predict_proba(te[FEATS])[:,1]
        msk=p.notna(); print(name,"recovered AUC %.3f | oracle AUC %.3f"%(roc_auc_score(X.ys[msk],p[msk]),roc_auc_score(X.ys[msk],z[msk])))
