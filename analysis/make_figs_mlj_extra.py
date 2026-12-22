"""Additional result figures for the Machine Learning journal version (real run outputs only, same style as
make_figs_mlj.py).

Usage: python analysis/make_figs_mlj_extra.py <iu_runs_root> <celeba_runs_root> <results_dir> <out_dir>

FigLabels  (a) per-label Spearman rho with vs without counterfactual losses (IU-CXR findings, CelebA attributes);
           (b, c) inference-time ablations: change in macro AUROC per component (mean and SD over seeds).
FigCalib   reliability after temperature scaling (IU-CXR, CelebA) and macro risk-coverage curves.
FigNIH     NIH ChestX-ray14 zero-shot AUROC per shared finding (with patient-bootstrap CI) and by patient subgroup.
FigXAI     faithfulness of the gate, Grad-CAM and Integrated Gradients under eight perturbations (IU-CXR, seed 42).
FigIUgate  IU-CXR mean gate weight per finding and expert over predicted-positive test images (five seeds).
FigROC     IU-CXR ROC curves per finding (vertical average over seeds, band = range).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IU, CB, RES, OUT = (Path(a) for a in sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
import os
IU_SEEDS = [42, 7, 123, 2024, 31337]
CB_SEEDS = [int(v) for v in os.environ.get("CELEBA_SEEDS", "42,7,123,2024,31337").split(",")]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#444444",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "stix"})
INK, MUTE, GRID = "#222222", "#6B6B6B", "#E4E4E4"
C_TR, C_BASE, C_NO = "#2C6FB7", "#D9732E", "#9A9A9A"
C_IU, C_CB = "#2C6FB7", "#2E9152"
MODEL_C = {"TRACE-MoE": C_TR, "ConvNeXt-T baseline": C_BASE, "DenseNet-121": "#B8860B", "ViT-S/16": "#7B5EA7", "Plain MoE": "#C2557A"}


def save(fig, name):
    for ext, kw in [("pdf", {}), ("png", {"dpi": 600}), ("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


def style(ax, grid="y"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=2)


def title(ax, t):
    ax.set_title(t, fontsize=8, loc="left", color=INK)


npz = lambda p: np.load(p, allow_pickle=True)
iu_labels = json.load(open(IU / "data_info.json"))["labels"]
cb_labels = json.load(open(CB / "data_info.json"))["labels"]
nm = lambda l: l.replace("_", " ").replace("5 o Clock", "5 o'clock")

# ------------------------------------------------------------------ FigLabels
fig = plt.figure(figsize=(6.9, 2.6))
gs = fig.add_gridspec(1, 2, wspace=0.85)
iu_r = {k: np.nanmean([pd.read_csv(IU / f"{t}_seed{s}/trace/faithfulness_per_class.csv").set_index("label").spearman.reindex(iu_labels).values
                    for s in IU_SEEDS], 0) for k, t in [("cf", "pair"), ("no", "trace_nocf")]}
cbf = pd.read_csv(RES / "celeba/faithfulness_per_attribute.csv").set_index("attribute")
lab_rows = [{"domain": "IU-CXR", "label": l, "rho_CF": x, "rho_noCF": y} for l, x, y in zip(iu_labels, iu_r["cf"], iu_r["no"])] + \
           [{"domain": "CelebA", "label": l, "rho_CF": r["TRACE-MoE"], "rho_noCF": r["TRACE-MoE w/o CF"]} for l, r in cbf.iterrows()]

NAMES = {"single_expert": "global expert only", "uniform_gate": "uniform gate", "no_rel": "relevance prior off",
         "no_stab": "stability term off", "no_anat": "partition correction off", "drop_G": "drop global expert",
         "drop_RL": "drop right-lung expert", "drop_LL": "drop left-lung expert", "drop_CM": "drop cardio-med. expert",
         "drop_EYE": "drop eye expert", "drop_MTH": "drop mouth-chin expert", "drop_TOP": "drop top-of-head expert",
         "no_asym": "asymmetry token off"}
ab = pd.read_csv(RES / "ablations_all.csv"); ab = ab[ab.method == "TRACE-MoE"]
full = ab[ab.variant == "full"].set_index("seed").macro_AUROC
iu_ab = {v: (g.set_index("seed").macro_AUROC - full).values for v, g in ab.groupby("variant") if v in NAMES}
cb_ab = {}
for s in CB_SEEDS:
    L = json.loads(str(npz(CB / f"celeba_pair_seed{s}/trace/test_predictions.npz")["ablation"]))
    f0 = [x for x in L if x["variant"] == "full"][0]["macro_AUROC"]
    for x in L:
        if x["variant"] in NAMES:
            cb_ab.setdefault(x["variant"], []).append(x["macro_AUROC"] - f0)
abl_rows = []
for k, (dom, D, col) in enumerate([("IU-CXR", iu_ab, C_IU), ("CelebA", cb_ab, C_CB)]):
    ax = fig.add_subplot(gs[k])
    items = sorted(((v, np.mean(d), np.std(d, ddof=1)) for v, d in D.items()), key=lambda t: t[1], reverse=True)
    y = np.arange(len(items))
    m = np.array([t[1] for t in items]); sd = np.array([t[2] for t in items])
    ax.barh(y, m, 0.62, color=[col if v < -0.002 else "#C9D7EA" if col == C_IU else "#C7E3CF" for v in m], zorder=2)
    ax.errorbar(m, y, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([NAMES[t[0]] for t in items], fontsize=6.4)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel(r"$\Delta$ macro AUROC vs. full model")
    title(ax, f"({'ab'[k]}) {dom}"); style(ax, "x")
    for v, mm, ss in items:
        abl_rows.append({"domain": dom, "variant": v, "dAUROC_mean": mm, "dAUROC_sd": ss, "seeds": len(D[v])})
save(fig, "FigAblation")
pd.DataFrame(lab_rows).to_csv(OUT / "Fig2c_rho_per_label.csv", index=False)
pd.DataFrame(abl_rows).to_csv(OUT / "FigAblation_data.csv", index=False)

# ------------------------------------------------------------------ FigCalib
def reliability(P, Y, bins=10, mask=None):
    p, y = P.ravel(), Y.ravel()
    if mask is not None:
        k = mask.ravel() > 0; p, y = p[k], y[k]
    e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    mp, my, n = [], [], []
    for b in range(bins):
        k = idx == b
        if k.sum() >= 20:
            mp.append(p[k].mean()); my.append(y[k].mean()); n.append(k.sum())
    return np.array(mp), np.array(my)


def risk_cov(P, Y, th):
    """Macro risk-coverage curve over labels with the maximum-probability confidence max(p, 1 - p);
    returns the coverage grid, the macro selective-risk curve and the macro AURC (mean selective risk)."""
    grid = np.linspace(0.005, 1, 200); curves, au = [], []
    for c in range(P.shape[1]):
        p, y = P[:, c], Y[:, c]; err = ((p >= th[c]) != (y == 1)).astype(float)
        o = np.argsort(-np.maximum(p, 1 - p), kind="stable"); risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
        au.append(risk.mean()); curves.append(np.interp(grid, np.arange(1, len(o) + 1) / len(o), risk))
    return grid, np.mean(curves, 0), float(np.mean(au))


AURC_ROWS = []
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw={"wspace": 0.38})
cal_rows = []
for j, (dom, root, tag, seeds) in enumerate([("IU-CXR", IU, "pair", IU_SEEDS), ("CelebA", CB, "celeba_pair", CB_SEEDS)]):
    ax = axs[j]; ax.plot([0, 1], [0, 1], color=MUTE, lw=0.6, ls=(0, (2, 2)))
    for kind, col, lab in [("trace", C_TR, "TRACE-MoE"), ("baseline", C_BASE, "ConvNeXt-T baseline")]:
        R = [npz(root / f"{tag}_seed{s}/{kind}/test_predictions.npz") for s in seeds]
        P = np.concatenate([r["p"] for r in R]); Y = np.concatenate([r["Y"] for r in R])
        M = np.concatenate([r["M"] for r in R]) if "M" in R[0].files else None
        mp, my = reliability(P, Y, mask=M)
        ax.plot(mp, my, "-o", color=col, ms=2.6, lw=1.0, label=lab)
        g, rc, au = zip(*[risk_cov(r["p"], r["Y"], r["th"]) for r in R])
        rc = np.array(rc); AURC_ROWS.append({"domain": dom, "model": lab, "AURC_mean": np.mean(au), "AURC_sd": np.std(au, ddof=1)})
        axs[2].plot(g[0], rc.mean(0), color=col, lw=1.0, ls="-" if dom == "IU-CXR" else (0, (4, 1.5)),
                    label=f"{lab}, {dom}")
        cal_rows += [{"domain": dom, "model": lab, "bin_mean_p": a_, "observed": b_} for a_, b_ in zip(mp, my)]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed positive rate" if j == 0 else "")
    title(ax, f"({'ab'[j]}) Reliability, {dom}"); style(ax, "both")
    if j == 0:
        ax.legend(frameon=False, fontsize=6.2, loc="upper left")
axs[2].set_xlabel("coverage (share of label decisions kept)"); axs[2].set_ylabel("selective error rate")
axs[2].legend(frameon=False, fontsize=5.6, loc="upper left"); title(axs[2], "(c) Risk–coverage"); style(axs[2], "both")
save(fig, "FigCalib")
pd.DataFrame(AURC_ROWS).to_csv(OUT / "FigCalib_AURC.csv", index=False); print(pd.DataFrame(AURC_ROWS).round(4))
pd.DataFrame(cal_rows).to_csv(OUT / "FigCalib_data.csv", index=False)

# ------------------------------------------------------------------ FigNIH
pf = pd.read_csv(RES / "revision3/nih_per_finding_ci.csv")
sg = pd.read_csv(RES / "revision3/nih_subgroups_same_runs.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.4), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.25})
x = np.arange(len(pf)); w = 0.36
a.bar(x - w / 2, pf.Baseline_AUROC, w, color=C_BASE, label="ConvNeXt-T baseline", zorder=2)
a.bar(x + w / 2, pf.TRACE_AUROC, w, color=C_TR, label="TRACE-MoE", zorder=2)
a.errorbar(x + w / 2, pf.TRACE_AUROC, yerr=[pf.TRACE_AUROC - pf.TRACE_sampling_CI_lo, pf.TRACE_sampling_CI_hi - pf.TRACE_AUROC],
           fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.4, zorder=3)
a.set_xticks(x); a.set_xticklabels([f.replace("Pleural ", "Pl. ") for f in pf.finding], rotation=35, ha="right", fontsize=6.6)
a.set_ylim(0.5, 0.85); a.set_ylabel("AUROC on NIH (zero-shot)")
a.legend(frameon=False, fontsize=6.2, loc="upper left"); title(a, "(a) Per shared finding"); style(a)
groups = list(dict.fromkeys(sg.group)); models = ["DenseNet-121", "Plain MoE", "ViT-S/16", "ConvNeXt-T baseline", "TRACE-MoE"]
xs = np.arange(len(groups)); w = 0.16
for i, mname in enumerate(models):
    d = sg[sg.model == mname].set_index("group").reindex(groups)
    b.bar(xs + (i - 2) * w, d.AUROC, w, color=MODEL_C[mname], label=mname, zorder=2)
b.set_xticks(xs); b.set_xticklabels([g.replace("Age<40", "<40 y").replace("Age40-59", "40–59 y").replace("Age>=60", "≥60 y") for g in groups], fontsize=6.6)
b.set_ylim(0.5, 0.78); b.set_ylabel("macro AUROC on NIH")
b.legend(frameon=False, fontsize=5.8, ncol=3, loc="upper left", columnspacing=0.8, handlelength=1.0)
title(b, "(b) By patient subgroup"); style(b)
save(fig, "FigNIH")

# ------------------------------------------------------------------ FigXAI
X = pd.read_csv(RES / "mlj_revision" / "iu_xai_allseeds.csv")   # retrained checkpoints, five seeds
X["explanation"] = X.explanation.map({"Gate": "gate", "Grad-CAM": "gradcam", "Integrated Gradients": "ig"})
PERT = ["blur17", "blur33", "blur65", "mean", "zero", "inpaint", "rand", "mismatch", "donor", "prior"]
PN = {"blur17": "blur\n17", "blur33": "blur 33\n(train)", "blur65": "blur\n65", "mean": "mean", "zero": "zero",
      "inpaint": "in-\npaint", "rand": "random\nshift", "mismatch": "other\nimage", "donor": "matched\ndonor", "prior": "prior\nmask"}
SER = [("trace", "gate", C_TR, "-", "o", "TRACE-MoE gate"), ("trace", "gradcam", C_TR, (0, (3, 1.5)), "s", "TRACE-MoE Grad-CAM"),
       ("trace", "ig", C_TR, (0, (1, 1.2)), "^", "TRACE-MoE Integrated Gradients"),
       ("nocf", "gate", C_NO, "-", "o", "w/o CF gate"), ("nocf", "gradcam", C_NO, (0, (3, 1.5)), "s", "w/o CF Grad-CAM"),
       ("nocf", "ig", C_NO, (0, (1, 1.2)), "^", "w/o CF Integrated Gradients")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.22})
for col_, sd_, ax, ttl, yl in [("rho", "rho_sd", axs[0], r"(a) Spearman $\rho$, explanation vs. logit drop", r"$\rho$"),
                               ("top", None, axs[1], "(b) Top-region agreement", "agreement")]:
    for mdl, ex, c, ls, mk, lab in SER:
        d = X[(X.model == mdl) & (X.explanation == ex)].set_index("perturbation")
        keys = [k for k in PERT if k in d.index]
        xs = [PERT.index(k) for k in keys]
        yv = d.loc[keys, col_].values; first = True
        for seg in [[i for i, x in enumerate(xs) if x < 6], [i for i, x in enumerate(xs) if x >= 6]]:
            if seg:
                ax.plot([xs[i] for i in seg], yv[seg], ls=ls, marker=mk, ms=3, lw=0.9, color=c, label=lab if first else None); first = False
        if sd_:
            ax.errorbar(xs, d.loc[keys, col_].values, d.loc[keys, sd_].values, fmt="none", ecolor=c, elinewidth=0.5, capsize=0)
    ax.set_xticks(range(len(PERT))); ax.set_xticklabels([PN[p] for p in PERT], fontsize=6.0)
    ax.axvline(5.5, color=MUTE, lw=0.6, ls=(0, (1, 2)))
    if col_ == "top":
        ax.axhline(1 / 3, color=MUTE, lw=0.6, ls=(0, (2, 2))); ax.text(9.4, 1 / 3 + 0.004, "chance", fontsize=6, color=MUTE, ha="right", va="bottom")
    else:
        ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_ylabel(yl); title(ax, ttl); style(ax)
axs[0].legend(frameon=False, fontsize=6.2, ncol=3, loc="upper center", bbox_to_anchor=(1.1, -0.24))
save(fig, "FigXAI")

# ------------------------------------------------------------------ FigIUgate
M = []
for s in IU_SEEDS:
    r = npz(IU / f"pair_seed{s}/trace/test_predictions.npz"); P, th, gate = r["p"], r["th"], r["gate"]
    M.append([gate[P[:, c] >= th[c], c].mean(0) for c in range(len(iu_labels))])
Mx = np.nanmean(np.array(M), 0)
R0 = np.array(json.load(open(IU / "data_info.json"))["R0"]) if "R0" in json.load(open(IU / "data_info.json")) else None
fig, ax = plt.subplots(figsize=(3.3, 3.1))
im = ax.imshow(Mx, cmap="Blues", vmin=0, vmax=max(0.6, Mx.max()), aspect="auto")
for i in range(Mx.shape[0]):
    for e in range(Mx.shape[1]):
        ax.text(e, i, f"{Mx[i, e]:.2f}", ha="center", va="center", fontsize=6, color="white" if Mx[i, e] > 0.42 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels(["global", "right\nlung", "left\nlung", "cardio-\nmediast."], fontsize=6.6)
ax.xaxis.tick_top(); ax.tick_params(length=0)
ax.set_yticks(range(len(iu_labels))); ax.set_yticklabels(iu_labels, fontsize=6.6)
for s_ in ax.spines.values():
    s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
cb.set_label("mean gate weight (predicted positives)", fontsize=6.4)
save(fig, "FigIUgate")
pd.DataFrame(Mx, index=iu_labels, columns=["global", "RL", "LL", "CM"]).to_csv(OUT / "FigIUgate_data.csv")

# ------------------------------------------------------------------ FigROC
from sklearn.metrics import roc_curve, roc_auc_score
grid = np.linspace(0, 1, 201)
fig, axs = plt.subplots(3, 4, figsize=(6.9, 5.0), sharex=True, sharey=True, gridspec_kw={"wspace": 0.12, "hspace": 0.38})
for c, l in enumerate(iu_labels):
    ax = axs.flat[c]; ax.plot([0, 1], [0, 1], color=MUTE, lw=0.5, ls=(0, (2, 2)))
    for kind, col, lab in [("baseline", C_BASE, "baseline"), ("trace", C_TR, "TRACE-MoE")]:
        T, A = [], []
        for s in IU_SEEDS:
            r = npz(IU / f"pair_seed{s}/{kind}/test_predictions.npz"); y, p = r["Y"][:, c], r["p"][:, c]
            fpr, tpr, _ = roc_curve(y, p); T.append(np.interp(grid, fpr, tpr)); A.append(roc_auc_score(y, p))
        T = np.array(T)
        ax.fill_between(grid, T.min(0), T.max(0), color=col, alpha=0.15, lw=0)
        ax.plot(grid, T.mean(0), color=col, lw=0.9, label=f"{lab} {np.mean(A):.3f}")
    n = int(npz(IU / "pair_seed42/trace/test_predictions.npz")["Y"][:, c].sum())
    ax.set_title(f"{l} (n+ = {n})", fontsize=6.8, color=INK, pad=2)
    ax.legend(frameon=False, fontsize=5.4, loc="lower right", handlelength=1.0)
    style(ax, None); ax.set_aspect("equal")
axs.flat[-1].axis("off")
for ax in axs[:, 0]:
    ax.set_ylabel("sensitivity", fontsize=7)
for ax in axs[-1, :]:
    ax.set_xlabel("1 − specificity", fontsize=7)
axs[1, 3].set_xlabel("1 − specificity", fontsize=7); axs[1, 3].tick_params(labelbottom=True)
save(fig, "FigROC")
print("written", sorted(p.name for p in OUT.iterdir() if p.suffix == ".pdf"))

# ------------------------------------------------------------------ FigData
mi = pd.read_csv(IU / "split_manifest.csv"); mc = pd.read_csv(CB / "split_manifest.csv")
cov = pd.read_csv(RES / "celeba/conformal_per_attribute.csv").set_index("attribute")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [0.8, 1.6], "wspace": 0.22})
SPL = [("train", "training", "#9DB9DD"), ("val", "validation", "#6E98CF"), ("calib", "calibration", "#2C6FB7"), ("test", "test", "#1B3F6B")]
order = mi[mi.split.isin(["train", "val", "calib", "test"])][iu_labels].sum().sort_values(ascending=False).index.tolist()
xx = np.arange(len(order)); w = 0.2
for i, (sp, lab, col) in enumerate(SPL):
    a.bar(xx + (i - 1.5) * w, mi[mi.split == sp][order].sum().values, w, color=col, label=lab, zorder=2)
a.set_xticks(xx); a.set_xticklabels(order, rotation=40, ha="right", fontsize=6.2)
a.set_ylabel("positive images"); a.legend(frameon=False, fontsize=6, loc="upper right")
title(a, "(a) IU-CXR: positives per finding and split"); style(a)
splits_cb = mc.split.unique().tolist()
cal_name = "calib" if "calib" in splits_cb else [s for s in splits_cb if "cal" in s][0]
pc, pt = mc[mc.split == cal_name][cb_labels].mean(), mc[mc.split == "test"][cb_labels].mean()
d = (pt - pc).sort_values()
xx = np.arange(len(d))
ctest = pd.read_csv(RES / "mlj_revision" / "celeba_coverage_tests.csv").set_index("attribute")
out = [bool(ctest.loc[l, "holm_sig_all_seeds"]) for l in d.index]
b.bar(xx, d.values, 0.7, color=[C_BASE if o else "#BDBDBD" for o in out], zorder=2)
b.axhline(0, color=INK, lw=0.6)
b.set_xticks(xx); b.set_xticklabels([nm(l) for l in d.index], rotation=70, ha="right", fontsize=6.0)
b.set_ylabel("prevalence: test − calibration")
from matplotlib.patches import Patch
b.legend(handles=[Patch(color=C_BASE, label=f"coverage deviates after Holm correction in every seed ({sum(out)})"),
                  Patch(color="#BDBDBD", label=f"no consistent deviation ({len(out) - sum(out)})")],
         frameon=False, fontsize=6, loc="upper left")
title(b, "(b) CelebA: prevalence shift between official partitions"); style(b)
save(fig, "FigData")
pd.DataFrame({"prev_calib": pc, "prev_test": pt, "diff": pt - pc}).to_csv(OUT / "FigData_celeba_prevalence.csv")
print("FigData done", mc.split.unique())
