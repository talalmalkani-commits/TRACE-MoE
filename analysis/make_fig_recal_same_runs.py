"""Fig. C1: few-shot NIH recalibration for the same runs as the main NIH results
(TRACE-MoE retrained, null metadata token; ConvNeXt-T baseline unchanged)."""
import os, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
R = os.environ.get('TRACE_RUNS', 'outputs/trace_moe'); O = 'figures/'
CT, CB = '#257de0', '#f47230'
N7 = ['Atelectasis', 'Cardiomegaly', 'Pleural Effusion', 'Edema', 'Nodule', 'Emphysema', 'Hernia']
def nocal_cov(pattern):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))]); d = d[d.label.isin(N7)]
    return d.groupby('label')['coverage_pos(sens_guarantee)'].mean().mean()
ref = {'trace': nocal_cov(f'{R}/r3_trace_seed*/trace/external_nih_chestxray14_test_nullmeta_conformal.csv'),
       'baseline': nocal_cov(f'{R}/pair_seed*/baseline/external_nih_chestxray14_test_conformal.csv')}
print('coverage without recalibration', ref)
df = pd.read_csv('results/revision3/recal_rows_same_runs.csv')
m = df.groupby(['model', 'npat', 'seed', 'rep']).agg(ece=('ece', 'mean'), cov=('cov', 'mean'), pred=('pred', 'mean'), acc=('acc', 'mean')).reset_index()
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for k, col, nm in [('baseline', CB, 'ConvNeXt-T baseline'), ('trace', CT, 'TRACE-MoE')]:
    g = m[(m.model == k) & (m.npat > 0)].groupby('npat'); x = np.array(sorted(m[m.npat > 0].npat.unique()))
    for ax, met in zip(axs, ['cov', 'ece', 'acc']):
        ax.errorbar(x * (0.96 if k == 'baseline' else 1.04), g[met].mean().values, yerr=g[met].std().values, color=col, marker='o', ms=5, lw=2, capsize=3, label=nm)
    axs[0].axhline(ref[k], color=col, ls=':', lw=1.2); axs[1].axhline(m[(m.model == k) & (m.npat == 0)].ece.mean(), color=col, ls=':', lw=1.2)
axs[0].axhline(0.9, color='#666666', ls='--', lw=1); axs[0].text(45, 0.9005, 'target 0.90', fontsize=7, color='#666666', ha='left', va='bottom')
axs[0].set_ylabel('Coverage of positive cases (macro)'); axs[1].set_ylabel('ECE (macro)'); axs[2].set_ylabel('Accuracy of Predict decisions')
for ax, t in zip(axs, ['(a) Sensitivity guarantee', '(b) Calibration', '(c) Automated accuracy']):
    ax.set_xlabel('NIH patients used for recalibration'); ax.set_title(t, fontsize=9, loc='left'); ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks([50, 100, 200, 400], ['50', '100', '200', '400'])
axs[2].legend(fontsize=7, loc='lower right'); axs[1].text(0.98, 0.02, 'dotted lines: IU parameters, no recalibration', transform=axs[1].transAxes, ha='right', va='bottom', fontsize=7, color='#666666')
fig.tight_layout(); fig.savefig(O + 'fig-r11.png', dpi=600); fig.savefig(O + 'fig-r11.pdf'); plt.close(fig)
