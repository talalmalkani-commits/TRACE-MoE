"""Fig. 2: positive images per finding in each split and label co-occurrence (IU-CXR, from split_manifest.csv)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.environ.get("TRACE_RUNS", "outputs/trace_moe")
M = pd.read_csv(os.path.join(R, "split_manifest.csv"))
F = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Lung Opacity", "Edema", "Nodule",
     "Calcified Granuloma", "Emphysema", "Fracture", "Hernia", "Support Devices"]
S = [("train", "Train"), ("val", "Validation"), ("calib", "Calibration"), ("test", "Test")]
fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1]})
x = np.arange(len(F)); w = 0.2
for k, (s, n) in enumerate(S):
    a.bar(x + (k - 1.5) * w, M.loc[M.split == s, F].sum().values, w, label=n)
a.set_xticks(x); a.set_xticklabels(F, rotation=45, ha="right"); a.set_ylabel("Positive images")
a.set_title("Positive Images per Finding in Each Split"); a.set_ylim(0, 400); a.legend(loc="upper left", ncol=4, fontsize=8, frameon=False)
Y = M[F].values.astype(float); C = (Y.T @ Y) / np.maximum(Y.sum(0)[:, None], 1)
np.fill_diagonal(C, np.nan)
im = b.imshow(C, cmap="Blues", vmin=0, vmax=0.5)
b.set_xticks(range(len(F))); b.set_xticklabels(F, rotation=45, ha="right"); b.set_yticks(range(len(F))); b.set_yticklabels(F)
b.set_title("Finding Co-occurrence Heatmap  P(column | row)"); fig.colorbar(im, ax=b, fraction=0.046)
fig.tight_layout(); fig.savefig("figures/fig-001.png", dpi=600); plt.close(fig)
print(M.groupby("split")[F].sum().astype(int).to_string())
