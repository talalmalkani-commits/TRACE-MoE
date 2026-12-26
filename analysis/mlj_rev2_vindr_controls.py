"""MLJ revision 2: label-level vs image-specific controls of mlj_revision_controls.py (label-mean gate, within-label
centring, cross-image and region-shuffle nulls) for the VinDr-CXR runs on the grouped split.
Usage: python analysis/mlj_rev2_vindr_controls.py <trace_moe_vindr root> <out_csv_prefix> [seeds]"""
import os, sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score
NPERM = 200; ALPHA = 0.1
rng = np.random.RandomState(0); NPERM = 200; ALPHA = 0.1

def pairs(z):
    pos = z["faith_P"] >= z["th"][None]
    return z["faith_G"], z["faith_D"], pos

def controls(z):
    G, D, pos = pairs(z); C = G.shape[1]
    g, d = G[pos], D[pos]; lab = np.where(pos)[1]
    r = {"n_pairs": int(pos.sum()), "rho": stats.spearmanr(g.ravel(), d.ravel())[0]}
    gm = np.zeros_like(g); gc, dc = np.zeros_like(g), np.zeros_like(d)
    for c in range(C):
        k = lab == c
        if k.any():
            gm[k] = g[k].mean(0); gc[k] = g[k] - g[k].mean(0); dc[k] = d[k] - d[k].mean(0)
    r["rho_label_mean_gate"] = stats.spearmanr(gm.ravel(), d.ravel())[0]
    r["rho_within_label_centred"] = stats.spearmanr(gc.ravel(), dc.ravel())[0]
    cross, regs = [], []
    for _ in range(NPERM):
        gs = g.copy()
        for c in range(C):
            k = np.where(lab == c)[0]; gs[k] = g[rng.permutation(k)]
        cross.append(stats.spearmanr(gs.ravel(), d.ravel())[0])
        idx = np.argsort(rng.rand(*g.shape), 1); regs.append(stats.spearmanr(np.take_along_axis(g, idx, 1).ravel(), d.ravel())[0])
    r.update(rho_cross_image_mean=np.mean(cross), rho_cross_image_q975=np.quantile(cross, .975),
             rho_region_shuffle_mean=np.mean(regs), rho_region_shuffle_q975=np.quantile(regs, .975))
    # within-label centred agreement per label (image-specific part), median over labels with >= 20 pairs
    per = [stats.spearmanr(gc[lab == c].ravel(), dc[lab == c].ravel())[0] for c in range(C) if (lab == c).sum() >= 20]
    r["within_label_rho_median_over_labels"] = float(np.nanmedian(per)); r["n_labels_within_rho_pos"] = int(np.sum(np.array(per) > 0))
    r["n_labels_used"] = len(per)
    return r


root, outp = Path(sys.argv[1]), sys.argv[2]
seeds = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "42,7,123,2024,31337").split(",")]
rows = []
for m, tag in {"TRACE-MoE": "vindr_pair", "TRACE-MoE w/o CF": "vindr_nocf"}.items():
    for s in seeds:
        f = root / f"{tag}_seed{s}" / "trace" / "test_predictions.npz"
        if f.exists():
            rows.append({"dataset": "VinDr-CXR", "model": m, "seed": s, **controls(np.load(f, allow_pickle=True))})
R = pd.DataFrame(rows); R.to_csv(outp + "_runs.csv", index=False)
S = R.groupby(["dataset", "model"]).agg(["mean", "std"]).drop(columns="seed"); S.columns = [f"{a}_{b}" for a, b in S.columns]
S.to_csv(outp + ".csv"); print(S.round(3).T.to_string())
