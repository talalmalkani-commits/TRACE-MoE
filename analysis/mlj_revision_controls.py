"""Machine Learning journal revision: controls that separate the fixed spatial prior from image-specific evidence,
CelebA conformal coverage uncertainty with multiple-comparison control, and CelebA identity-level resampling.
All numbers come from the saved per-image outputs (no retraining).
  IU-CXR : outputs/trace_moe/{pair,trace_nocf}_seed*/trace/test_predictions.npz (5 seeds)
  CelebA : CELEBA_DIR/celeba_{pair,nocf}_seed*/trace/test_predictions.npz (3 seeds) + identity_CelebA.txt
Faithfulness pairs = (image, label, region) with the label predicted positive (p >= validation threshold), as in the paper.
Controls:
  (1) label-mean gate: each image's gate is replaced by the mean gate of its label (over the same predicted-positive images);
      the Spearman rho with the real drops then measures what a fixed, label-level allocation (the prior) explains.
  (2) within-label centred rho: gates and drops are centred per (label, region) before pooling, removing label-level
      structure; what remains is image-specific agreement.
  (3) cross-image shuffle: gates of one image paired with drops of another image of the same label (200 permutations).
  (4) region-shuffle null: region order permuted independently inside each (image, label) gate vector (200 permutations)."""
import os, sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score
IU = Path("outputs/trace_moe"); CB = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/cbrun/trace_moe")
IDF = sys.argv[2] if len(sys.argv) > 2 else "/tmp/cid/identity_CelebA.txt"
OUT = Path("results/mlj_revision"); OUT.mkdir(parents=True, exist_ok=True)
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

SKIP = os.environ.get("SKIP_EARLY") == "1"
CB_SEEDS = [int(v) for v in os.environ.get("CELEBA_SEEDS", "42,7,123").split(",")]
rows = []
for ds, root, seeds, runs in [("IU-CXR", IU, [42, 7, 123, 2024, 31337], {"TRACE-MoE": "pair", "TRACE-MoE w/o CF": "trace_nocf"}),
                              ("CelebA", CB, [42, 7, 123, 2024, 31337], {"TRACE-MoE": "celeba_pair", "TRACE-MoE w/o CF": "celeba_nocf"}),
                              ("VinDr-CXR", Path(os.environ.get("VINDR_DIR", "/nonexistent")), [42, 7, 123], {"TRACE-MoE": "vindr_pair", "TRACE-MoE w/o CF": "vindr_nocf"})]:
    for m, tag in runs.items():
        for s in seeds:
            f = root / f"{tag}_seed{s}" / "trace" / "test_predictions.npz"
            if f.exists() and not SKIP:
                rows.append({"dataset": ds, "model": m, "seed": s, **controls(np.load(f, allow_pickle=True))})
                print(rows[-1], flush=True)
if not SKIP:
  R = pd.DataFrame(rows); R.to_csv(OUT / "prior_vs_image_controls_runs.csv", index=False)
  S = R.groupby(["dataset", "model"]).agg(["mean", "std"]).drop(columns="seed"); S.columns = [f"{a}_{b}" for a, b in S.columns]
  S.to_csv(OUT / "prior_vs_image_controls.csv"); print(S.round(3).T.to_string())

# ---------------- CelebA conformal coverage: finite-sample test + multiple comparisons ----------------
def betabinom_two_sided(x, n, a, b):
    pmf = stats.betabinom.pmf(np.arange(n + 1), n, a, b)
    return float(min(1.0, pmf[pmf <= pmf[x] * (1 + 1e-9)].sum()))

def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj

def bh(p):
    o = np.argsort(p)[::-1]; m = len(p); adj = np.empty(m); run = 1
    for i, j in enumerate(o):
        run = min(run, p[j] * m / (m - i)); adj[j] = run
    return adj

cov_rows = []
for s in CB_SEEDS:
    d = CB / f"celeba_pair_seed{s}" / "trace"
    z = np.load(d / "test_predictions.npz", allow_pickle=True)
    cp = pd.read_csv(d / ("conformal_evidence_adaptive_CP.csv" if (d / "conformal_evidence_adaptive_CP.csv").exists() else "conformal_standard_mondrian_CP.csv"))
    ncal = (z["Y_cal"] * z["M_cal"]).sum(0).astype(int); ntest = (z["Y"] * z["M"]).sum(0).astype(int)
    for c, l in enumerate(cp.label.values):
        n, nt = ncal[c], ntest[c]; k = int(np.ceil((n + 1) * (1 - ALPHA)))
        cov = float(cp.loc[cp.label == l, "coverage_pos(sens_guarantee)"].iloc[0]); x = int(round(cov * nt))
        ci = stats.binomtest(x, nt).proportion_ci(0.95, method="exact")
        # covered test positives under exchangeability: Beta-binomial(n_test, k, n + 1 - k) over calibration and test draws
        lo, hi = stats.betabinom.ppf([0.025, 0.975], nt, k, n + 1 - k) / nt
        cov_rows.append(dict(seed=s, attribute=l, n_cal_pos=n, n_test_pos=nt, coverage=cov, cp_lo=ci.low, cp_hi=ci.high,
                             bb_lo=lo, bb_hi=hi, p_exch=betabinom_two_sided(x, nt, k, n + 1 - k)))
CV = pd.DataFrame(cov_rows)
CV["p_holm"] = CV.groupby("seed").p_exch.transform(lambda v: holm(v.values))
CV["p_bh"] = CV.groupby("seed").p_exch.transform(lambda v: bh(v.values))
CV.to_csv(OUT / "celeba_coverage_tests_runs.csv", index=False)
summ = CV.groupby("seed").agg(outside_bb_range=("p_exch", lambda v: int((v < 0.05).sum())),
                              holm_sig=("p_holm", lambda v: int((v < 0.05).sum())), bh_sig=("p_bh", lambda v: int((v < 0.05).sum())),
                              holm_sig_low=("p_holm", lambda v: int(((v < 0.05) & (CV.loc[v.index, "coverage"] < 0.9)).sum())))
print(summ)
A = CV.groupby("attribute").agg(n_cal_pos=("n_cal_pos", "first"), n_test_pos=("n_test_pos", "first"), coverage=("coverage", "mean"),
                                cp_lo=("cp_lo", "mean"), cp_hi=("cp_hi", "mean"), bb_lo=("bb_lo", "first"), bb_hi=("bb_hi", "first"),
                                p_exch_max=("p_exch", "max"), holm_sig_all_seeds=("p_holm", lambda v: bool((v < 0.05).all())),
                                bh_sig_all_seeds=("p_bh", lambda v: bool((v < 0.05).all())))
A.to_csv(OUT / "celeba_coverage_tests.csv"); json.dump({"per_seed": summ.reset_index().to_dict("records"),
    "holm_sig_all_seeds": int(A.holm_sig_all_seeds.sum()), "bh_sig_all_seeds": int(A.bh_sig_all_seeds.sum())},
    open(OUT / "celeba_coverage_tests_summary.json", "w"), indent=1, default=int)
print(f"Holm-significant in all {len(CB_SEEDS)} seeds:", int(A.holm_sig_all_seeds.sum()), "| BH:", int(A.bh_sig_all_seeds.sum()))

# ---------------- CelebA identity overlap and identity-level bootstrap ----------------
ident = pd.read_csv(IDF, sep=" ", header=None, names=["image_id", "identity"]).set_index("image_id").identity
man = pd.read_csv(CB / "split_manifest.csv", usecols=["image_id", "split"]); man["identity"] = man.image_id.map(ident)
sets = {s: set(man.identity[man.split == s]) for s in ["train", "val", "calib", "test"]}
overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for a in sets for b in sets if a < b}
overlap.update({f"n_identities_{s}": len(v) for s, v in sets.items()}); print("identity overlap", overlap)
B = 1000; boot = {}
L = lambda f: {k: v for k, v in np.load(f, allow_pickle=True).items() if k in ("p", "Y", "M", "image_id", "faith_G", "faith_D", "faith_P", "faith_idx", "th")}
zb = {s: L(CB / f"celeba_pair_seed{s}" / "baseline" / "test_predictions.npz") for s in CB_SEEDS}
zt = {s: L(CB / f"celeba_pair_seed{s}" / "trace" / "test_predictions.npz") for s in CB_SEEDS}
zn = {s: L(CB / f"celeba_nocf_seed{s}" / "trace" / "test_predictions.npz") for s in CB_SEEDS}
tid = pd.Series(zt[42]["image_id"]).map(ident).values; ui, inv = np.unique(tid, return_inverse=True)
groups = [np.where(inv == i)[0] for i in range(len(ui))]
def mauc(z, ii):
    if "Yp" not in z: z["Yp"] = [(z["Y"][:, c], z["p"][:, c]) for c in range(z["Y"].shape[1])]
    return np.mean([roc_auc_score(y[ii], p[ii]) for y, p in z["Yp"]])
def _unused(z, ii):
    return np.mean([roc_auc_score(z["Y"][ii, c], z["p"][ii, c]) for c in range(z["Y"].shape[1])])
def frho(z, rows=None):
    G, D, pos = pairs(z)
    if rows is not None:
        G, D, pos = G[rows], D[rows], pos[rows]
    return stats.spearmanr(G[pos].ravel(), D[pos].ravel())[0]
point_auc = np.mean([mauc(zt[s], np.arange(len(tid))) - mauc(zb[s], np.arange(len(tid))) for s in zt])
point_rho = np.mean([frho(zt[s]) - frho(zn[s]) for s in zt])
da, dr = [], []
fgroups = {}
for s in zt:
    fi = np.searchsorted(ui, tid[zt[s]["faith_idx"]]); fgroups[s] = [np.where(fi == i)[0] for i in range(len(ui))]
assert all((zt[s]["faith_idx"] == zn[s]["faith_idx"]).all() for s in zt)
for b in range(B):
    pick = rng.choice(len(ui), len(ui)); ii = np.concatenate([groups[i] for i in pick])
    dr.append(np.mean([frho(zt[s], rows) - frho(zn[s], rows) for s in zt
                       for rows in [np.concatenate([fgroups[s][i] for i in pick])]]))
# (identity-level bootstrap of the AUROC difference: analysis/celeba_stats.py with CELEBA_IDENTITY_FILE)
res = dict(identity_overlap=overlap, n_test_identities=len(ui), auroc_diff=point_auc,
           rho_diff=point_rho, rho_diff_ci=[float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))], rho_boot_B=len(dr))
json.dump(res, open(OUT / "celeba_identity_bootstrap.json", "w"), indent=1, default=float); print(res)
