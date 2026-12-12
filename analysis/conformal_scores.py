import os
import numpy as np, math, pandas as pd
R=os.environ.get('TRACE_RUNS','outputs/trace_moe')
H=lambda p:-(p*np.log(np.clip(p,1e-8,1))+(1-p)*np.log(np.clip(1-p,1e-8,1)))
def q(s,a):
    n=len(s); k=math.ceil((n+1)*(1-a)); return np.inf if k>n or n==0 else np.sort(s)[k-1]
def fit(p,u,Y,M,lam,mu,a=0.1):
    sg=np.exp(lam*0.5*u/mu); s1,s0=(1-p)/sg,p/sg; C=p.shape[1]
    q1=np.array([q(s1[(M[:,c]>0)&(Y[:,c]==1),c],a) for c in range(C)]); q0=np.array([q(s0[(M[:,c]>0)&(Y[:,c]==0),c],a) for c in range(C)])
    return q1,q0
def decide(p,u,lam,mu,q1,q0):
    sg=np.exp(lam*0.5*u/mu); in1=(1-p)/sg<=q1; in0=p/sg<=q0; size=in1.astype(int)+in0
    return np.where(size==1,0,np.where(size==2,1,2)), in1, in0
def evalset(dec,in1,in0,Y,M):
    cov=[];pr=[];acc=[]
    for c in range(Y.shape[1]):
        m=M[:,c]>0; y=Y[m,c]; pos=y==1
        cov.append(in1[m,c][pos].mean()); d=dec[m,c]; pr.append((d==0).mean())
        auto=d==0; yh=in1[m,c].astype(int)
        acc.append((yh[auto]==y[auto]).mean() if auto.any() else np.nan)
    return np.mean(cov),np.mean(pr),np.nanmean(acc)
rows=[]
for s in [42,7,123,2024,31337]:
  for k in ['trace','baseline']:
    d=np.load(f'{R}/pair_seed{s}/{k}/test_predictions.npz',allow_pickle=True)
    uc,uv,ut=H(d['p_cal']),H(d['p_val']),H(d['p'])
    mu=uc.mean()
    best=None
    for lam in [0,0.25,0.5,1,2,4,-0.5,-1,-2]:
        q1,q0=fit(d['p_cal'],uc,d['Y_cal'],d['M_cal'],lam,mu)
        dv,i1,i0=decide(d['p_val'],uv,lam,mu,q1,q0)
        cv,pv,av=evalset(dv,i1,i0,d['Y_val'],d['M_val'])
        dt,j1,j0=decide(d['p'],ut,lam,mu,q1,q0)
        ct,pt,at=evalset(dt,j1,j0,d['Y'],d['M'])
        rows.append(dict(seed=s,model=k,lam=lam,val_pred=pv,test_cov=ct,test_pred=pt,test_acc=at))
df=pd.DataFrame(rows)
print(df.groupby(['model','lam'])[['val_pred','test_cov','test_pred','test_acc']].mean().round(3))
