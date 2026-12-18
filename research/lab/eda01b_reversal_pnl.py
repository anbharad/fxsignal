import numpy as np, pandas as pd, sys
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
H1=Path("/home/claude/h01data"); PAIRS=["eurusd","gbpusd","usdjpy","usdchf","eurchf","euraud"]
def load(p,s):
    fr=[pd.read_csv(H1/f"{p}-h1-{s}-{y}.csv.gz") for y in range(2012,2021)]
    d=pd.concat(fr); d.index=pd.to_datetime(d.timestamp,unit="ms",utc=True); return d
res=[]
for p in PAIRS:
    a,b=load(p,"ask"),load(p,"bid"); b=b[b.volume>0]
    mid=((a.close+b.close)/2).reindex(b.index).dropna(); spr=(a.close-b.close).reindex(mid.index)
    lr=np.log(mid)
    for look in [480,1500]:
        sig=lr.diff(look); fwd=lr.shift(-120)-lr
        for off in range(0,120,24):
            df=pd.DataFrame({"s":sig,"f":fwd,"spr":spr/mid}).dropna()
            df=df[(df.index>="2013-01-01")&(df.index<"2021-01-01")].iloc[off::120]
            pos=-np.sign(df.s)
            g=pos*df.f*1e4
            cost=(df.spr+2*0.4*(0.01 if p=="usdjpy" else 0.0001)/1)*1e4  # spread + markup/slip both sides (approx, in bp of price)
            cost=df.spr*1e4/1 + 0.8*(1e4*(0.01 if p=="usdjpy" else 0.0001))/df.index.to_series().map(lambda t:1).values/ mid.reindex(df.index).values*1  # pips->bp
            fin=1.5/100/365*5*1e4
            net=g-cost-fin
            for y,gy in pd.DataFrame({"g":g,"n":net}).groupby(df.index.year):
                res.append(dict(pair=p,look=look,off=off,year=y,gross=gy.g.mean(),net=gy.n.mean(),n=len(gy)))
            res.append(dict(pair=p,look=look,off=off,year=0,gross=g.mean(),net=net.mean(),n=len(g),
                pear=pearsonr(df.s,df.f)[0],spear=spearmanr(df.s,df.f)[0]))
R=pd.DataFrame(res)
T=R[R.year==0]
print(T.groupby(["look","pair"])[["gross","net","pear","spear","n"]].mean().round(2).to_string())
print(T.groupby("look")[["gross","net","pear","spear"]].mean().round(2))
Y=R[R.year>0].groupby(["look","year"])[["gross","net"]].mean().round(1).unstack(0)
print(Y.to_string())
print("offset spread (look 480):",T[T.look==480].groupby("off").gross.mean().round(1).to_dict())
