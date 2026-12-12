import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
R=os.environ.get('TRACE_RUNS','outputs/trace_moe'); O='figures/'
CT,CB='#257de0','#f47230'
L=['Atelectasis','Cardiomegaly','Pleural Effusion','Lung Opacity','Edema','Nodule','Calcified Granuloma','Emphysema','Fracture','Hernia','Support Devices']
S=[42,7,123,2024,31337]
D={k:[np.load(f'{R}/pair_seed{s}/{k}/test_predictions.npz',allow_pickle=True) for s in S] for k in ['trace','baseline']}
# ---- r9 ROC small multiples (mean over seeds, vertical averaging)
fpr_grid=np.linspace(0,1,201)
fig,axs=plt.subplots(3,4,figsize=(10,7.6)); axs=axs.ravel()
for c,l in enumerate(L):
    ax=axs[c]
    for k,col,nm in [('baseline',CB,'ConvNeXt-T baseline'),('trace',CT,'TRACE-MoE')]:
        tp=[];au=[]
        for d in D[k]:
            m=d['M'][:,c]>0; y=d['Y'][m,c]; p=d['p'][m,c]
            f,t,_=roc_curve(y,p); tp.append(np.interp(fpr_grid,f,t)); au.append(roc_auc_score(y,p))
        tp=np.array(tp); tp[:,0]=0
        ax.plot(fpr_grid,tp.mean(0),color=col,lw=2,label=f'{nm} {np.mean(au):.3f}')
        ax.fill_between(fpr_grid,tp.min(0),tp.max(0),color=col,alpha=0.12,lw=0)
    ax.plot([0,1],[0,1],ls='--',color='#999999',lw=0.8)
    ax.set_title(f'{l} (n+ = {int(D["trace"][0]["Y"][:,c].sum())})',fontsize=9,loc='left')
    ax.legend(fontsize=6.5,loc='lower right',handlelength=1.2); ax.set_xlim(0,1); ax.set_ylim(0,1.01)
    if c%4==0: ax.set_ylabel('Sensitivity')
    if c>=7: ax.set_xlabel('1 − specificity')
axs[-1].axis('off')
fig.tight_layout(); fig.savefig(O+'fig-r9.png',dpi=300); plt.close(fig)
# ---- r10 reliability + risk-coverage
def rel(k,raw=False):
    ps=[];ys=[]
    for d in D[k]:
        m=d['M']>0; ps.append((d['p_raw'] if raw else d['p'])[m]); ys.append(d['Y'][m])
    p=np.concatenate(ps); y=np.concatenate(ys); e=np.linspace(0,1,16); i=np.clip(np.digitize(p,e)-1,0,14)
    x=[p[i==b].mean() for b in range(15) if (i==b).sum()>=20]; yy=[y[i==b].mean() for b in range(15) if (i==b).sum()>=20]; n=[(i==b).sum() for b in range(15) if (i==b).sum()>=20]
    return np.array(x),np.array(yy),np.array(n)
def rc(k):
    curves=[]
    grid=np.linspace(0.05,1,96)
    for d in D[k]:
        per=[]
        for c in range(11):
            m=d['M'][:,c]>0; p=d['p'][m,c]; y=d['Y'][m,c]; err=((p>=d['th'][c])!=(y>0.5)).astype(float)
            o=np.argsort(-np.maximum(p,1-p)); r=np.cumsum(err[o])/np.arange(1,len(o)+1); cov=np.arange(1,len(o)+1)/len(o)
            per.append(np.interp(grid,cov,r))
        curves.append(np.mean(per,0))
    return grid,np.array(curves)
fig,axs=plt.subplots(1,2,figsize=(9.5,3.8))
ax=axs[0]; ax.plot([0,1],[0,1],ls='--',color='#999999',lw=0.8)
for k,col,nm in [('baseline',CB,'ConvNeXt-T baseline'),('trace',CT,'TRACE-MoE')]:
    x,y,n=rel(k); ax.plot(x,y,'-o',color=col,ms=5,lw=2,label=f'{nm}, temperature-scaled')
    x,y,n=rel(k,True); ax.plot(x,y,':',color=col,lw=1.5,marker='s',ms=3.5,label=f'{nm}, uncalibrated')
ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed positive rate'); ax.legend(fontsize=7,loc='upper left')
ax.set_title('(a) Reliability, all findings pooled over 5 seeds',fontsize=9,loc='left'); ax.set_xlim(0,1); ax.set_ylim(0,1)
ax=axs[1]
for k,col,nm in [('baseline',CB,'ConvNeXt-T baseline'),('trace',CT,'TRACE-MoE')]:
    g,cv=rc(k); ax.plot(g,cv.mean(0),color=col,lw=2,label=nm); ax.fill_between(g,cv.min(0),cv.max(0),color=col,alpha=0.12,lw=0)
ax.set_xlabel('Coverage (share of decisions kept)'); ax.set_ylabel('Selective error rate (macro)'); ax.legend(fontsize=8)
ax.set_title('(b) Risk–coverage, confidence = max(p̄, 1 − p̄)',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig(O+'fig-r10.png',dpi=300); plt.close(fig)
# ---- r11 few-shot recalibration
df=pd.read_csv('results/recal_rows.csv')
m=df.groupby(['model','npat','seed','rep']).agg(ece=('ece','mean'),cov=('cov','mean'),pred=('pred','mean'),acc=('acc','mean')).reset_index()
ref={'trace':(0.879,0.071),'baseline':(0.920,0.079)}
fig,axs=plt.subplots(1,3,figsize=(11,3.4))
for k,col,nm in [('baseline',CB,'ConvNeXt-T baseline'),('trace',CT,'TRACE-MoE')]:
    g=m[(m.model==k)&(m.npat>0)].groupby('npat'); x=np.array(sorted(m[m.npat>0].npat.unique()))
    for ax,met in zip(axs,['cov','ece','acc']):
        mu=g[met].mean().values; sd=g[met].std().values
        ax.errorbar(x*(0.96 if k=='baseline' else 1.04),mu,yerr=sd,color=col,marker='o',ms=5,lw=2,capsize=3,label=nm)
    axs[0].axhline(ref[k][0],color=col,ls=':',lw=1.2); axs[1].axhline(m[(m.model==k)&(m.npat==0)].ece.mean(),color=col,ls=':',lw=1.2)
axs[0].axhline(0.9,color='#666666',ls='--',lw=1); axs[0].text(45,0.9005,'target 0.90',fontsize=7,color='#666666',ha='left',va='bottom')
axs[0].set_ylabel('Coverage of positive cases (macro)'); axs[1].set_ylabel('ECE (macro)'); axs[2].set_ylabel('Accuracy of Predict decisions')
for ax,t in zip(axs,['(a) Sensitivity guarantee','(b) Calibration','(c) Automated accuracy']):
    ax.set_xlabel('NIH patients used for recalibration'); ax.set_title(t,fontsize=9,loc='left'); ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks([50,100,200,400],['50','100','200','400'])
axs[2].legend(fontsize=7,loc='lower right'); axs[1].text(0.98,0.02,'dotted lines: IU parameters, no recalibration',transform=axs[1].transAxes,ha='right',va='bottom',fontsize=7,color='#666666')
fig.tight_layout(); fig.savefig(O+'fig-r11.png',dpi=300); plt.close(fig)
print('ok')
