"""IU-CXR near-duplicate sensitivity analysis: macro AUROC of every model after removing the test images most similar
to a training/validation/calibration image (analysis_dup/dup_scores.npz from src/trace_moe_revision3.py).
Usage: python analysis/dup_sensitivity.py outputs/trace_moe results/revision3
"""
import numpy as np, pandas as pd, json
from scipy.stats import rankdata
from scipy import stats
import sys
R=sys.argv[1].rstrip('/')+'/'; OUT=sys.argv[2]; S=[42,7,123,2024,31337]
L=json.load(open(R+'data_info.json'))['labels']
z=np.load(R+'analysis_dup/dup_scores.npz',allow_pickle=True)
ids=z['test_image_id'].astype(str); dm=dict(zip(ids,z['deep_max'])); pm=dict(zip(ids,z['pix_max']))
def auc(y,p):
    n1=y.sum();n0=len(y)-n1
    if n1==0 or n0==0: return np.nan
    r=rankdata(p);return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
M={'TRACE-MoE':('pair','trace'),'ConvNeXt-T':('pair','baseline'),'w/o CF':('trace_nocf','trace'),'ViT-S/16':('vit','baseline'),'DenseNet-121':('densenet','baseline'),'Plain MoE':('plain_moe','plain_moe')}
runs={m:[np.load(R+f'{t}_seed{s}/{k}/test_predictions.npz',allow_pickle=True) for s in S] for m,(t,k) in M.items()}
img=runs['TRACE-MoE'][0]['image_id'].astype(str)
for rs in runs.values():
    for r in rs: assert (r['image_id'].astype(str)==img).all()
d=np.array([dm[i] for i in img]); px=np.array([pm[i] for i in img])
refthr=np.percentile(z['deep_ref_max'],95)
def macro(r,keep):
    Y,Mk,P=r['Y'][keep],r['M'][keep],r['p'][keep]
    return np.nanmean([auc(Y[Mk[:,c]>0,c],P[Mk[:,c]>0,c]) for c in range(len(L))])
sets=[('All test images',np.ones(len(img),bool))]
for q in [5,10,20]:
    thr=np.percentile(d,100-q); sets.append((f'Excluding the {q}% most similar (deep feature cosine > {thr:.3f})',d<=thr))
sets.append((f'Excluding images above the 95th percentile of within-reference similarity ({refthr:.3f})',d<=refthr))
thrp=np.percentile(px,90); sets.append((f'Excluding the 10% most similar in pixel space (cosine > {thrp:.3f})',px<=thrp))
rows=[]
for name,keep in sets:
    pt={m:np.array([macro(r,keep) for r in rs]) for m,rs in runs.items()}
    dd=pt['TRACE-MoE']-pt['ConvNeXt-T']; h=stats.t.ppf(.975,4)*dd.std(ddof=1)/np.sqrt(5)
    row={'subset':name,'n_images':int(keep.sum())}
    for m in runs: row[m]=pt[m].mean()
    row.update(diff=dd.mean(),lo=dd.mean()-h,hi=dd.mean()+h,seeds_pos=int((dd>0).sum()))
    rows.append(row)
df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(4).to_string())
df.to_csv(OUT.rstrip('/')+'/dup_sensitivity.csv',index=False)
print('refthr',refthr,'n test above ref thr',(d>refthr).sum())
