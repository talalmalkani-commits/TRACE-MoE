"""Result figures for the Machine Learning journal version (real run outputs only).

Usage: python analysis/make_figs_mlj.py <iu_runs_root> <celeba_runs_root> <out_dir> [<vindr_runs_root>]
CELEBA_SEEDS (env, default 42,7,123,2024,31337) selects the CelebA seeds.

Fig2  faithfulness in both domains: (a) Spearman rho between gate weight and logit drop per seed, with and without
      the counterfactual losses; (b) mean logit drop when the top-gated region is perturbed, the same mask at a
      random shift, and the sham perturbation (TRACE-MoE, mean and seed SD).
Fig3  CelebA: mean gate weight per expert for each attribute (predicted-positive test images, seed mean), with the
      attribute's prior region marked, for TRACE-MoE and TRACE-MoE without the counterfactual losses.
Fig4  per-label positive-case coverage of the label-conditional conformal step against the number of calibration
      positives, with the 2.5-97.5% range of the Beta(k, n+1-k) law of realised coverage at alpha = 0.1.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

IU, CB, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
import os
VIN = Path(sys.argv[4]) if len(sys.argv) > 4 else None
IU_SEEDS, ALPHA = [42, 7, 123, 2024, 31337], 0.1
CB_SEEDS = [int(v) for v in os.environ.get("CELEBA_SEEDS", "42,7,123,2024,31337").split(",")]
VIN_SEEDS = [int(v) for v in os.environ.get("VINDR_SEEDS", "42,7,123").split(",")]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#444444",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "stix"})
INK, MUTE, GRID = "#222222", "#6B6B6B", "#E4E4E4"
C_TR, C_NO = "#2C6FB7", "#9A9A9A"                       # TRACE-MoE, without CF
C_TOP, C_RND, C_SHAM = "#2C6FB7", "#D9732E", "#BDBDBD"
GROUPS = {
    "EYE": ["Arched_Eyebrows", "Bags_Under_Eyes", "Bushy_Eyebrows", "Eyeglasses", "Narrow_Eyes"],
    "MTH": ["5_o_Clock_Shadow", "Big_Lips", "Double_Chin", "Goatee", "Mouth_Slightly_Open", "Mustache", "No_Beard",
            "Smiling", "Wearing_Lipstick"],
    "TOP": ["Bald", "Bangs", "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Receding_Hairline", "Straight_Hair",
            "Wavy_Hair", "Wearing_Hat"],
}


def save(fig, name):
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", {"dpi": 600}), ("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


def style(ax, ygrid=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=2)


def load(root, tag, kind, seeds):
    out = []
    for s in seeds:
        d = root / f"{tag}_seed{s}" / kind
        if (d / "test_predictions.npz").exists():
            out.append((s, np.load(d / "test_predictions.npz", allow_pickle=True), json.load(open(d / "summary.json")),
                        pd.read_csv(d / "conformal_standard_mondrian_CP.csv")))
    return out


def faith(r):
    G, D, P, th = r["faith_G"], r["faith_D"], r["faith_P"], r["th"]
    pos = P >= th[None]
    g, d, dr = G[pos], D[pos], r["faith_Drand"][pos]
    top = g.argmax(1); i = np.arange(len(d))
    return {"rho": stats.spearmanr(g.ravel(), d.ravel())[0], "top": d[i, top].mean(), "rand": dr[i, top].mean(),
            "sham": r["faith_Dsham"][pos].mean()}


DOM = {"Chest radiographs\n(IU-CXR)": (IU, "pair", "trace_nocf", IU_SEEDS)}
if VIN is not None:
    DOM["Chest radiographs\n(VinDr-CXR)"] = (VIN, "vindr_pair", "vindr_nocf", VIN_SEEDS)
DOM["Face attributes\n(CelebA)"] = (CB, "celeba_pair", "celeba_nocf", CB_SEEDS)
R = {}
for name, (root, tp, tn, seeds) in DOM.items():
    R[name] = {"trace": load(root, tp, "trace", seeds), "nocf": load(root, tn, "trace", seeds),
               "norel": load(root, "celeba_norel", "trace", seeds) if root == CB else []}
    print(name.replace("\n", " "), {k: [s for s, *_ in v] for k, v in R[name].items()})

# ------------------------------------------------------------------ Fig 2
fig, (a, b, c3) = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1.15, 1.35, 0.95], "wspace": 0.42})
rows = []
for j, name in enumerate(DOM):
    for k, (key, col, lab) in enumerate([("trace", C_TR, "TRACE-MoE"), ("nocf", C_NO, "w/o counterfactual losses")]):
        v = np.array([faith(r)["rho"] for _, r, _, _ in R[name][key]])
        if not len(v):
            continue
        x = j + (k - 0.5) * 0.34
        jit = np.linspace(-0.06, 0.06, len(v)) if len(v) > 1 else np.zeros(1)
        a.scatter(x + jit, v, s=14, color=col, edgecolor="white", linewidth=0.5, zorder=3,
                  label=lab if j == 0 else None)
        a.plot([x - 0.11, x + 0.11], [v.mean()] * 2, color=INK, lw=1.2, zorder=4)
        a.text(x, v.max() + 0.07, f"{v.mean():.2f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=6.6, color=INK)
        rows.append({"domain": name.split("\n")[1].strip("()"), "model": lab, "seeds": len(v), "rho_mean": v.mean(),
                     "rho_sd": v.std(ddof=1) if len(v) > 1 else np.nan})
a.axhline(0, color=MUTE, lw=0.6, ls=(0, (2, 2)))
a.set_xticks(range(len(DOM))); a.set_xticklabels([n.split("\n")[1].strip("()") for n in DOM], fontsize=7)
a.set_xlim(-0.6, len(DOM) - 0.4); a.set_ylim(-0.45, 1.05)
a.set_ylabel(r"Spearman $\rho$ (gate weight vs. logit drop)")
a.set_title("(a) Gate–effect correlation per seed", fontsize=8, loc="left", color=INK)
a.legend(frameon=False, fontsize=6.6, loc="lower left", handletextpad=0.2, borderaxespad=0.1)
style(a)

w = 0.22
for j, name in enumerate(DOM):
    F = [faith(r) for _, r, _, _ in R[name]["trace"]]
    if not F:
        continue
    for k, (key, col, lab) in enumerate([("top", C_TOP, "top-gated region"), ("rand", C_RND, "same mask, shifted"),
                                         ("sham", C_SHAM, "sham (background)")]):
        v = np.array([f[key] for f in F]); x = j + (k - 1) * (w + 0.03)
        b.bar(x, v.mean(), w, color=col, label=lab if j == 0 else None, zorder=2)
        if len(v) > 1:
            b.errorbar(x, v.mean(), v.std(ddof=1), color=INK, lw=0.7, capsize=1.8, zorder=3)
        b.text(x, v.mean() + (v.std(ddof=1) if len(v) > 1 else 0) + 0.05, f"{v.mean():.2f}", ha="center", va="bottom",
               fontsize=6.4, color=INK)
        rows.append({"domain": name.split("\n")[1].strip("()"), "model": "TRACE-MoE", "drop": key, "mean": v.mean(),
                     "sd": v.std(ddof=1) if len(v) > 1 else np.nan})
b.set_xticks(range(len(DOM))); b.set_xticklabels([n.split("\n")[1].strip("()") for n in DOM], fontsize=7)
b.set_ylabel("Mean logit drop")
b.set_title("(b) Logit drop by perturbation", fontsize=8, loc="left", color=INK)
b.set_ylim(0, 4.3)
b.legend(frameon=False, fontsize=6.4, loc="upper center", ncol=1, handlelength=1.0, handletextpad=0.3)
style(b)
# (c) per-label rho with vs without counterfactual losses
iu_labels = json.load(open(IU / "data_info.json"))["labels"]
iu_r = {k: np.nanmean([pd.read_csv(IU / f"{t}_seed{s}/trace/faithfulness_per_class.csv").set_index("label").spearman.reindex(iu_labels).values
                    for s in IU_SEEDS], 0) for k, t in [("cf", "pair"), ("no", "trace_nocf")]}
c3.plot([-0.5, 1], [-0.5, 1], color=MUTE, lw=0.6, ls=(0, (2, 2)))
cbp = None
for f in [Path(sys.argv[2]).parent / "results/celeba/faithfulness_per_attribute.csv",
          Path(__file__).resolve().parent.parent / "results/celeba/faithfulness_per_attribute.csv"]:
    if f.exists():
        cbp = pd.read_csv(f).set_index("attribute"); break
if cbp is not None:
    c3.scatter(cbp["TRACE-MoE w/o CF"], cbp["TRACE-MoE"], s=11, color="#2E9152", edgecolor="white", lw=0.4,
               label=f"CelebA attributes ({len(cbp)})", zorder=3)
c3.scatter(iu_r["no"], iu_r["cf"], s=15, marker="s", color=C_TR, edgecolor="white", lw=0.4,
           label=f"IU-CXR findings ({len(iu_labels)})", zorder=3)
if VIN is not None:
    vl = json.load(open(VIN / "data_info.json"))["labels"]
    vr = {k: np.nanmean([pd.read_csv(VIN / f"{t}_seed{s}/trace/faithfulness_per_class.csv").set_index("label").spearman.reindex(vl).values
                         for s in VIN_SEEDS], 0) for k, t in [("cf", "vindr_pair"), ("no", "vindr_nocf")]}
    c3.scatter(vr["no"], vr["cf"], s=15, marker="^", color="#7A4FA3", edgecolor="white", lw=0.4,
               label=f"VinDr-CXR findings ({len(vl)})", zorder=3)
c3.set_xlim(-0.5, 1); c3.set_ylim(-0.5, 1)
c3.set_xlabel(r"$\rho$ without CF losses"); c3.set_ylabel(r"$\rho$ with CF losses")
c3.set_title("(c) Per label", fontsize=8, loc="left", color=INK)
c3.legend(frameon=False, fontsize=6.0, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
style(c3); c3.xaxis.grid(True, color=GRID, lw=0.5)
save(fig, "Fig2")
pd.DataFrame(rows).to_csv(OUT / "Fig2_data.csv", index=False)

# ------------------------------------------------------------------ Fig 3 (CelebA gate map)
cb_trace, cb_nocf, cb_norel = (R["Face attributes\n(CelebA)"][k] for k in ["trace", "nocf", "norel"])
if cb_trace:
    labels = json.load(open(CB / "data_info.json"))["labels"]
    order = [l for g in ["EYE", "MTH", "TOP"] for l in GROUPS[g]]
    region = {l: i + 1 for i, g in enumerate(["EYE", "MTH", "TOP"]) for l in GROUPS[g]}

    def gate_map(runs):
        M = []
        for _, r, _, _ in runs:
            P, th, gate = r["p"], r["th"], r["gate"]
            M.append([gate[P[:, labels.index(l)] >= th[labels.index(l)], labels.index(l)].mean(0) for l in order])
        return np.nanmean(np.array(M), 0)

    panels = [("TRACE-MoE", cb_trace)] + ([("w/o counterfactual losses", cb_nocf)] if cb_nocf else []) \
        + ([(r"w/o relevance prior $R^0$", cb_norel)] if cb_norel else [])
    fig, axs = plt.subplots(1, len(panels), figsize=(1.6 * len(panels) + 1.1, 3.6), squeeze=False,
                            gridspec_kw={"wspace": 0.08})
    data = []
    for ax, (ttl, runs) in zip(axs[0], panels):
        Mx = gate_map(runs)
        im = ax.imshow(Mx, cmap="Blues", vmin=0, vmax=max(0.6, np.nanmax(Mx)), aspect="auto")
        for i, l in enumerate(order):
            ax.add_patch(plt.Rectangle((region[l] - 0.5, i - 0.5), 1, 1, fill=False, ec="#D9732E", lw=1.0))
            for e in range(4):
                ax.text(e, i, f"{Mx[i, e]:.2f}", ha="center", va="center", fontsize=4.6,
                        color="white" if Mx[i, e] > 0.42 else INK)
                data.append({"panel": ttl, "attribute": l, "expert": ["global", "EYE", "MTH", "TOP"][e], "mean_gate": Mx[i, e]})
        ax.set_xticks(range(4)); ax.set_xticklabels(["global", "eyes", "mouth-\nchin", "top of\nhead"], fontsize=6.5)
        ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([l.replace("_", " ").replace("5 o Clock", "5 o'clock") for l in order] if ax is axs[0][0] else [], fontsize=5.8)
        for y in [len(GROUPS["EYE"]) - 0.5, len(GROUPS["EYE"]) + len(GROUPS["MTH"]) - 0.5]:
            ax.axhline(y, color="white", lw=2.0)
        ax.set_title(ttl, fontsize=7.4, color=INK, pad=22)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axs[0].tolist(), fraction=0.04, pad=0.02, shrink=0.6)
    cb.set_label("mean gate weight (predicted positives)", fontsize=6.5); cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_visible(False)
    save(fig, "Fig3")
    pd.DataFrame(data).to_csv(OUT / "Fig3_data.csv", index=False)

# ------------------------------------------------------------------ Fig 4 (conformal coverage)
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj

fig, axs = plt.subplots(1, len(DOM), figsize=(2.45 * len(DOM), 2.5), gridspec_kw={"wspace": 0.25}, squeeze=False)
axs = axs[0]; rows = []
for ax, name in zip(axs, DOM):
    runs = R[name]["trace"]
    if not runs:
        continue
    z0 = runs[0][1]
    n_cal = ((z0["Y_cal"] == 1) & (z0["M_cal"] == 1)).sum(0).astype(int); n_t = ((z0["Y"] == 1) & (z0["M"] == 1)).sum(0).astype(int)
    cov = np.array([cp["coverage_pos(sens_guarantee)"].values for _, _, _, cp in runs])  # seeds x labels
    labs = runs[0][3]["label"].values
    kk = np.ceil((n_cal + 1) * (1 - ALPHA)).astype(int); ok = kk <= n_cal
    lo = np.where(ok, stats.betabinom.ppf(0.025, n_t, kk, np.maximum(n_cal + 1 - kk, 1)) / n_t, np.nan)
    hi = np.where(ok, stats.betabinom.ppf(0.975, n_t, kk, np.maximum(n_cal + 1 - kk, 1)) / n_t, np.nan)
    P = np.ones_like(cov)
    for si in range(len(cov)):
        for c in np.where(ok)[0]:
            x = int(round(cov[si, c] * n_t[c])); pmf = stats.betabinom.pmf(np.arange(n_t[c] + 1), n_t[c], kk[c], n_cal[c] + 1 - kk[c])
            P[si, c] = min(1, pmf[pmf <= pmf[x] * (1 + 1e-9)].sum())
        P[si, ok] = holm(P[si, ok])
    sig = (P < 0.05).all(0) & ok
    m = np.nanmean(cov, 0)
    ax.vlines(n_cal[ok], lo[ok], hi[ok], color="#C9DBEF", lw=3.2, zorder=1, label="95% range under exchangeability")
    ax.axhline(1 - ALPHA, color=C_TR, lw=0.8, ls=(0, (3, 2)), label=r"target $1-\alpha=0.9$")
    for msk, col, lab in [(ok & ~sig, INK, "label (mean, range over seeds)"), (sig, "#D9732E", "deviates in every seed (Holm)")]:
        if msk.any():
            ax.errorbar(n_cal[msk], m[msk], yerr=[m[msk] - np.nanmin(cov, 0)[msk], np.nanmax(cov, 0)[msk] - m[msk]], fmt="o", ms=3.2,
                        color=col, mfc=col, mec="white", mew=0.4, elinewidth=0.5, capsize=0, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if str(int(v))[0] in "25" else ""))
    ax.set_xlabel("calibration positives $n$ for the label")
    ax.set_ylim(0.55, 1.02)
    ax.set_title(f"({'abc'[list(DOM).index(name)]}) {name.split(chr(10))[1].strip('()')}", fontsize=8, loc="left", color=INK)
    style(ax)
    for l, n, nt, mm, a0, a1, l_, h_, sg in zip(labs, n_cal, n_t, m, np.nanmin(cov, 0), np.nanmax(cov, 0), lo, hi, sig):
        rows.append({"domain": name.split("\n")[1].strip("()"), "label": l, "n_cal_pos": n, "n_test_pos": nt, "coverage_mean": mm,
                     "coverage_min": a0, "coverage_max": a1, "range_lo": l_, "range_hi": h_, "holm_all_seeds": bool(sg), "always_deferred_n_lt_9": n < 9})
axs[0].set_ylabel("positive-case coverage")
h, l = axs[-1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.6, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.02), handletextpad=0.4, columnspacing=1.6)
save(fig, "Fig4")
pd.DataFrame(rows).to_csv(OUT / "Fig4_data.csv", index=False)
print("written", sorted(p.name for p in OUT.iterdir()))
