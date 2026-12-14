import os
import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.environ.get('TRACE_RUNS','outputs/trace_moe'); A = 'results'; O = 'figures/'
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
COL = {"TRACE-MoE": "#257de0", "ConvNeXt-T baseline": "#f47230", "TRACE-MoE w/o CF losses": "#00b894",
       "DenseNet-121": "#f2a600", "Plain MoE": "#ee7fac", "ViT-S/16": "#7f6bd6"}
MK = {"TRACE-MoE": "o", "ConvNeXt-T baseline": "s", "TRACE-MoE w/o CF losses": "D", "DenseNet-121": "^", "Plain MoE": "v", "ViT-S/16": "P"}
ORDER = ["DenseNet-121", "Plain MoE", "ViT-S/16", "ConvNeXt-T baseline", "TRACE-MoE w/o CF losses", "TRACE-MoE"]
LABS = json.load(open(f"{R}/data_info.json"))["labels"]
runs = pd.read_csv(f"{A}/runs_all.csv")

# Fig A: seed-level AUROC / F1
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, met, lab in zip(axs, ["AUROC", "F1", "Sens@Spec90"], ["Macro AUROC", "Macro F1", "Macro sensitivity at 90% specificity"]):
    for i, m in enumerate(ORDER):
        v = runs[runs.method == m][met].values
        ax.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, s=36, marker=MK[m], color=COL[m], edgecolor="white", linewidth=0.8, zorder=3)
        ax.plot([i - .25, i + .25], [v.mean()] * 2, color="#191919", lw=2, zorder=4)
    ax.set_xticks(range(len(ORDER)), ["DenseNet-121", "Plain MoE", "ViT-S/16", "ConvNeXt-T", "TRACE w/o CF", "TRACE-MoE"], rotation=30, ha="right")
    ax.set_title(lab, fontsize=9, loc="left"); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(O + "fig-r1.png", dpi=300); plt.close(fig)

# Fig B: per-finding AUROC dumbbell baseline vs TRACE
pf = pd.read_csv(f"{A}/per_finding_mean.csv")
b = pf[pf.method == "ConvNeXt-T baseline"].set_index("label").AUROC; t = pf[pf.method == "TRACE-MoE"].set_index("label").AUROC
order = t.sort_values().index
fig, ax = plt.subplots(figsize=(5.2, 3.8))
for i, l in enumerate(order):
    ax.plot([b[l], t[l]], [i, i], color="#cccccc", lw=2, zorder=1)
ax.scatter(b[order], range(len(order)), s=40, marker="s", color=COL["ConvNeXt-T baseline"], label="ConvNeXt-T baseline", zorder=3, edgecolor="white")
ax.scatter(t[order], range(len(order)), s=44, marker="o", color=COL["TRACE-MoE"], label="TRACE-MoE", zorder=3, edgecolor="white")
ax.set_yticks(range(len(order)), order); ax.set_xlabel("AUROC (mean of 5 seeds)"); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=8); fig.tight_layout(); fig.savefig(O + "fig-r2.png", dpi=300); plt.close(fig)

# Fig C: conformal coverage + triage shares (TRACE)
cp = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/pair_seed*/trace/conformal_evidence_adaptive_CP.csv")])
g = cp.groupby("label", sort=False)
cov = g["coverage_pos(sens_guarantee)"].agg(["mean", "std"]); sh = g[["predict_rate", "review_rate", "abstain_rate"]].mean()
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
x = np.arange(len(cov))
axs[0].errorbar(x, cov["mean"], yerr=cov["std"], fmt="o", color=COL["TRACE-MoE"], ecolor="#84b9f3", capsize=3, ms=6)
axs[0].axhline(0.9, ls="--", color="#666666", lw=1); axs[0].text(-0.4, 0.885, "target 0.90", ha="left", va="top", fontsize=8, color="#666666")
axs[0].set_xticks(x, cov.index, rotation=45, ha="right"); axs[0].set_ylabel("Coverage of positive cases"); axs[0].set_ylim(0.6, 1.02)
axs[0].set_title("(a) Per-finding sensitivity guarantee (mean ± SD, 5 seeds)", fontsize=9, loc="left"); axs[0].grid(axis="x", visible=False)
bot = np.zeros(len(sh))
for col, c, lab, hatch in [("predict_rate", "#257de0", "Predict", ""), ("review_rate", "#9dc8f7", "Review", ""), ("abstain_rate", "#0e3d7e", "Abstain", "")]:
    axs[1].bar(x, sh[col], bottom=bot, color=c, edgecolor="white", linewidth=1.5, label=lab, width=0.75); bot += sh[col].values
axs[1].set_xticks(x, sh.index, rotation=45, ha="right"); axs[1].set_ylabel("Share of decisions"); axs[1].set_ylim(0, 1)
axs[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8); axs[1].grid(axis="x", visible=False)
axs[1].set_title("(b) Triage actions", fontsize=9, loc="left", pad=18)
fig.tight_layout(); fig.savefig(O + "fig-r3.png", dpi=300); plt.close(fig)

# Fig D: mean gate heatmap
G = np.mean([np.load(f)["gate"].mean(0) for f in glob.glob(f"{R}/pair_seed*/trace/test_predictions.npz")], 0)
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.imshow(G, cmap="Blues", vmin=0, vmax=0.65, aspect="auto"); ax.grid(False)
for i in range(G.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if G[i, j] > 0.4 else "#191919")
ax.set_xticks(range(4), ["Global", "Right lung", "Left lung", "Cardio-\nmediastinal"]); ax.set_yticks(range(len(LABS)), LABS)
fig.tight_layout(); fig.savefig(O + "fig-r4.png", dpi=300); plt.close(fig)

# Fig E: faithfulness
fc = pd.read_csv(f"{A}/faithfulness_controls_all.csv")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
for i, m in enumerate(["TRACE-MoE w/o CF losses", "TRACE-MoE"]):
    v = runs[runs.method == m].faith_rho.values
    axs[0].scatter(np.full(len(v), i) + np.linspace(-.1, .1, len(v)), v, color=COL[m], marker=MK[m], s=40, edgecolor="white", zorder=3)
    axs[0].plot([i - .22, i + .22], [v.mean()] * 2, color="#191919", lw=2)
axs[0].axhline(0, color="#999999", lw=0.8); axs[0].set_xticks([0, 1], ["Without CF loss", "With CF loss"]); axs[0].set_xlim(-.6, 1.6)
axs[0].set_ylabel("Spearman ρ (gate weight vs logit drop)"); axs[0].set_title("(a) Gate–counterfactual agreement per seed", fontsize=9, loc="left"); axs[0].grid(axis="x", visible=False)
w = 0.36
for k, (m, off) in enumerate([("TRACE-MoE w/o CF losses", -w / 2), ("TRACE-MoE", w / 2)]):
    d = fc[fc.method == m]; mu = [d.drop_top.mean(), d.drop_randloc.mean(), d.drop_sham.mean()]; sd = [d.drop_top.std(), d.drop_randloc.std(), d.drop_sham.std()]
    axs[1].bar(np.arange(3) + off, mu, width=w, yerr=sd, color=COL[m], edgecolor="white", linewidth=1.5, capsize=3, label="With CF loss" if m == "TRACE-MoE" else "Without CF loss", error_kw={"ecolor": "#666666"})
axs[1].axhline(0, color="#999999", lw=0.8)
axs[1].set_xticks(range(3), ["Top-gated region", "Same mask,\nrandom location", "Background (sham)"]); axs[1].set_ylabel("Mean logit drop")
axs[1].legend(fontsize=8); axs[1].set_title("(b) Region blurring and controls (mean ± SD, 5 seeds)", fontsize=9, loc="left"); axs[1].grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(O + "fig-r5.png", dpi=300); plt.close(fig)

# Fig F: ablation delta AUROC
ab = pd.read_csv(f"{A}/ablations_all.csv"); ab = ab[ab.method == "TRACE-MoE"]
full = ab[ab.variant == "full"].set_index("seed").macro_AUROC
dd = ab[ab.variant != "full"].copy(); dd["d"] = dd.apply(lambda r: r.macro_AUROC - full[r.seed], axis=1)
s = dd.groupby("variant").d.agg(["mean", "std"]).sort_values("mean")
nice = {"no_anat": "Fixed prior partition", "no_asym": "No asymmetry token", "no_rel": "No relevance prior", "no_stab": "No stability term",
        "no_rel+no_stab": "No prior + no stability", "no_meta": "No metadata", "uniform_gate": "Uniform gate", "single_expert": "Global expert only",
        "drop_G": "Drop global expert", "drop_RL": "Drop right-lung expert", "drop_LL": "Drop left-lung expert", "drop_CM": "Drop cardio-mediastinal expert"}
fig, ax = plt.subplots(figsize=(5.4, 3.8))
ax.barh(range(len(s)), s["mean"], xerr=s["std"], color=["#257de0" if v < -0.002 else "#b6d5f8" for v in s["mean"]], edgecolor="white", capsize=3, error_kw={"ecolor": "#666666"})
ax.axvline(0, color="#666666", lw=0.8); ax.set_yticks(range(len(s)), [nice[v] for v in s.index]); ax.set_xlabel("ΔAUROC vs full model (mean ± SD, 5 seeds)")
ax.grid(axis="y", visible=False); fig.tight_layout(); fig.savefig(O + "fig-r6.png", dpi=300); plt.close(fig)

# Fig G: NIH per finding + subgroups
nih = pd.read_csv(f"{A}/nih_all.csv"); sub = pd.read_csv(f"{A}/nih_subgroups_all.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
fl = [c for c in nih.columns if c.startswith("AUROC_")]
meths = ["DenseNet-121", "Plain MoE", "ViT-S/16", "ConvNeXt-T baseline", "TRACE-MoE"]; w = 0.16
for k, m in enumerate(meths):
    v = nih[nih.method == m][fl].mean()
    axs[0].bar(np.arange(len(fl)) + (k - 2) * w, v.values, width=w, color=COL[m], edgecolor="white", linewidth=1, label=m)
axs[0].set_xticks(range(len(fl)), [c[6:] for c in fl], rotation=30, ha="right"); axs[0].set_ylim(0.5, 0.86); axs[0].set_ylabel("AUROC on NIH (seed mean)")
axs[0].legend(fontsize=7, ncol=2, loc="upper left"); axs[0].set_title("(a) External AUROC per finding", fontsize=9, loc="left"); axs[0].grid(axis="x", visible=False)
grp = ["Male", "Female", "Age<40", "Age40-59", "Age>=60", "PA", "AP"]
for k, m in enumerate(meths):
    v = sub[sub.method == m].groupby("group").AUROC.mean()[grp]
    axs[1].bar(np.arange(len(grp)) + (k - 2) * w, v.values, width=w, color=COL[m], edgecolor="white", linewidth=1)
axs[1].set_xticks(range(len(grp)), ["Male", "Female", "<40 y", "40–59 y", "≥60 y", "PA", "AP"]); axs[1].set_ylim(0.5, 0.76)
axs[1].set_ylabel("Macro AUROC on NIH"); axs[1].set_title("(b) External AUROC by subgroup", fontsize=9, loc="left"); axs[1].grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(O + "fig-r7.png", dpi=300); plt.close(fig)

# Fig H: decision curve + corruptions
dc = pd.read_csv(f"{A}/decision_curve.csv"); co = pd.read_csv(f"{A}/corruptions_all.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
for m in meths:
    d = dc[dc.method == m]; axs[0].plot(d.thr, d.NB, marker=MK[m], color=COL[m], lw=2, ms=5, label=m)
d = dc[dc.method == "TRACE-MoE"]; axs[0].plot(d.thr, d.NB_all, color="#999999", ls="--", lw=1, label="Treat all")
axs[0].axhline(0, color="#999999", lw=0.8, label="Treat none"); axs[0].set_ylim(-0.01, 0.04)
axs[0].set_xlabel("Threshold probability"); axs[0].set_ylabel("Net benefit (macro over 11 findings)"); axs[0].legend(fontsize=7)
axs[0].set_title("(a) Decision curves (seed mean)", fontsize=9, loc="left")
kinds = ["clean", "gauss_noise", "blur", "low_contrast", "gamma", "downsample", "rotation"]; kn = ["Clean", "Noise", "Blur", "Low\ncontrast", "Gamma", "Down-\nsample", "Rotation"]
for k, m in enumerate(meths):
    v = co[co.method == m][kinds].mean()
    axs[1].bar(np.arange(len(kinds)) + (k - 2) * w, v.values, width=w, color=COL[m], edgecolor="white", linewidth=1, label=m)
axs[1].set_xticks(range(len(kinds)), kn); axs[1].set_ylim(0.55, 0.82); axs[1].set_ylabel("Macro AUROC (IU test)")
axs[1].set_title("(b) Robustness to image corruptions", fontsize=9, loc="left"); axs[1].grid(axis="x", visible=False); axs[1].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); axs[1].set_ylim(0.55, 0.82)
fig.tight_layout(); fig.savefig(O + "fig-r8.png", dpi=300); plt.close(fig)
print("ok")
