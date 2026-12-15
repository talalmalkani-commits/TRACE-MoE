import os
import numpy as np, math, pandas as pd, sys
from scipy.optimize import minimize_scalar
R=os.environ.get('TRACE_RUNS','outputs/trace_moe')
# TRACE_TAG/TRACE_SUFFIX select the TRACE-MoE runs (default: original runs; revision 3: r3_trace + _nullmeta)
TTAG=os.environ.get('TRACE_TAG','pair'); TSUF=os.environ.get('TRACE_SUFFIX',''); OUTF=os.environ.get('RECAL_OUT','results/recal_rows.csv')
NIH=[0,1,2,4,5,7,9]  # indices of shared findings in label order
L=['Atelectasis','Cardiomegaly','Pleural Effusion','Lung Opacity','Edema','Nodule','Calcified Granuloma','Emphysema','Fracture','Hernia','Support Devices']
sig=lambda z:1/(1+np.exp(-z)); lg=lambda p:np.log(np.clip(p,1e-7,1-1e-7))-np.log(np.clip(1-p,1e-7,1))
def q(s,a=0.1):
    n=len(s); k=math.ceil((n+1)*(1-a)); return np.inf if k>n or n==0 else np.sort(s)[k-1]
def ece(y,p,b=15):
    e=np.linspace(0,1+1e-9,b+1); i=np.clip(np.digitize(p,e)-1,0,b-1); return sum((i==k).mean()*abs(y[i==k].mean()-p[i==k].mean()) for k in range(b) if (i==k).any())
def fitT(z,y):
    f=lambda lt:-np.mean(y*np.log(np.clip(sig(z/np.exp(lt)),1e-7,1))+(1-y)*np.log(np.clip(1-sig(z/np.exp(lt)),1e-7,1)))
    return np.exp(minimize_scalar(f,bounds=(-3,3),method='bounded').x)
rows=[]
for kind in ['trace','baseline']:
 for s in [42,7,123,2024,31337]:
  d=np.load(f'{R}/{TTAG}_seed{s}/trace/external_nih_chestxray14_test{TSUF}_predictions.npz' if kind=='trace' else f'{R}/pair_seed{s}/{kind}/external_nih_chestxray14_test_predictions.npz',allow_pickle=True)
  P,Y,conf,pid=d['p'],d['Y'],d['conf'],d['pid']
  up=np.unique(pid); rng=np.random.RandomState(s)
  for npat in [0,50,100,200,400]:
   for rep in range(10 if npat else 1):
    if npat:
      cal=np.isin(pid,rng.choice(up,npat,replace=False))
    else: cal=np.zeros(len(pid),bool)
    te=~cal
    for c in NIH:
      y=Y[:,c]; p=P[:,c]
      if npat==0:
        pt=p[te]; e=ece(y[te],pt)
        rows.append(dict(model=kind,seed=s,npat=0,rep=rep,label=L[c],ncal=0,npos_cal=0,ece=e)); continue
      yc=y[cal]; npos=int(yc.sum())
      T=fitT(lg(p[cal]),yc) if npos>0 else 1.0
      pc,pt=sig(lg(p[cal])/T),sig(lg(p[te])/T)
      q1=q(1-pc[yc==1]); q0=q(pc[yc==0])
      in1=(1-pt)<=q1; in0=pt<=q0; size=in1.astype(int)+in0
      dec=np.where(size==1,0,np.where(size==2,1,2))
      if kind=='trace':
        qc=np.quantile(conf[cal,c],0.98); dec=np.where(conf[te,c]>qc,2,dec)
      yt=y[te]; pos=yt==1; auto=dec==0
      rows.append(dict(model=kind,seed=s,npat=npat,rep=rep,label=L[c],ncal=int(cal.sum()),npos_cal=npos,ece=ece(yt,pt),
        cov=in1[pos].mean(),pred=auto.mean(),rev=(dec==1).mean(),abst=(dec==2).mean(),
        acc=(in1[auto].astype(int)==yt[auto]).mean() if auto.any() else np.nan))
df=pd.DataFrame(rows); df.to_csv(OUTF,index=False)
m=df.groupby(['model','npat','seed','rep']).agg(ncal=('ncal','first'),ece=('ece','mean'),cov=('cov','mean'),mincov=('cov','min'),pred=('pred','mean'),abst=('abst','mean'),acc=('acc','mean')).reset_index()
print(m.groupby(['model','npat']).agg(['mean','std']).drop(columns=['seed','rep'],level=0).round(3).to_string())
print(df[(df.model=='trace')&(df.npat>0)].groupby(['npat','label'])[['npos_cal','cov']].mean().round(3).unstack(0).to_string())
