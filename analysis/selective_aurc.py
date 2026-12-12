import os
import numpy as np
from scipy import stats
R=os.environ.get('TRACE_RUNS','outputs/trace_moe')
def aurc(err,conf):
    o=np.argsort(-conf); e=err[o]; r=np.cumsum(e)/np.arange(1,len(e)+1); return r.mean()
def eaurc(err,conf):
    rb=err.mean(); return aurc(err,conf)-(rb+(1-rb)*np.log(1-rb))
H=lambda p:-(p*np.log(np.clip(p,1e-8,1))+(1-p)*np.log(np.clip(1-p,1e-8,1)))
out={}
for s in [42,7,123,2024,31337]:
  for k in ['trace','baseline']:
    d=np.load(f'{R}/pair_seed{s}/{k}/test_predictions.npz',allow_pickle=True)
    p,Y,M,th=d['p'],d['Y'],d['M'],d['th']
    # per-finding AURC then macro (like paper?) -> pooled & macro
    res={}
    for name,cf in [('margin',np.abs(p-th)),('entropy',-H(p)),('alea',-d['alea']),('epi',-d['epi']),('maxprob',np.maximum(p,1-p))]:
      mac=[]
      for c in range(p.shape[1]):
        m=M[:,c]>0; err=((p[m,c]>=th[c])!=(Y[m,c]>0.5)).astype(float)
        mac.append(aurc(err,cf[m,c]))
      res[name]=np.mean(mac)
    out[(s,k)]=res
import pandas as pd
df=pd.DataFrame(out).T; df.index.names=['seed','model']
print(df.groupby('model').agg(['mean','std']).round(4).T)
for n in df.columns:
  a=df.xs('trace',level=1)[n]; b=df.xs('baseline',level=1)[n]
  print(n, round((a-b).mean(),4), (a<b).sum(), round(stats.ttest_rel(a,b).pvalue,3))
