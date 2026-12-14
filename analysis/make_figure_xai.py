"""Fig. r12: faithfulness of gate, Grad-CAM and Integrated Gradients across perturbations (seed-42 checkpoints)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
X = pd.read_csv("results/revision/xai_faithfulness.csv")
P = ["blur17", "blur33", "blur65", "mean", "zero", "inpaint", "rand", "mismatch"]
PN = ["Blur 17", "Blur 33\n(training)", "Blur 65", "Mean", "Zero", "Inpaint", "Random\nlocation", "Mismatched\nanatomy"]
series = [("TRACE-MoE", "Gate", "#257de0", "o"), ("TRACE-MoE", "Grad-CAM", "#257de0", "s"), ("TRACE-MoE", "Integrated Gradients", "#257de0", "^"),
          ("TRACE-MoE w/o CF losses", "Gate", "#00b894", "o"), ("ConvNeXt-T baseline", "Grad-CAM", "#f47230", "s"),
          ("ConvNeXt-T baseline", "Integrated Gradients", "#f47230", "^")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, met, lab in [(axs[0], "spearman", "(a) Spearman ρ, explanation vs logit drop"), (axs[1], "top_region_agreement", "(b) Top-region agreement")]:
    for k, (m, e, c, mk) in enumerate(series):
        d = X[(X.model == m) & (X.explanation == e)].set_index("perturbation").loc[P][met]
        ls = "-" if e == "Gate" else ("--" if e == "Grad-CAM" else ":")
        ax.plot(range(len(P)), d.values, ls=ls, marker=mk, color=c, lw=1.6, ms=5, label=f"{m.replace(' losses','')} · {e}")
    ax.set_xticks(range(len(P)), [n.replace("\n", " ") for n in PN], fontsize=7.5, rotation=35, ha="right"); ax.set_title(lab, fontsize=9, loc="left"); ax.grid(axis="x", visible=False)
    if met == "top_region_agreement":
        ax.axhline(1 / 3, color="#999999", lw=0.8, ls="--"); ax.text(7.4, 1 / 3 + 0.01, "chance", ha="right", fontsize=7, color="#666666")
    else:
        ax.axhline(0, color="#999999", lw=0.8)
h, l = axs[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=3)
fig.savefig("figures/fig-r12.png", dpi=300); plt.close(fig); print("ok")
