"""Revision-3 statistics: separate seed (optimisation) variability from test-sample (patient/report-level) uncertainty.

Usage: python analysis/revision3_stats.py <runs_root> <out_dir> [nih_trace_tag nih_trace_suffix [skip,list]]
  skip list: any of iu,nih,cp,macro,nihmacro
Outputs
  iu_per_finding_ci.csv      per finding and macro: AUROC mean over seeds, seed SD, 95% CI from a report-level cluster
                             bootstrap of the seed-averaged AUROC (sampling), and a two-level CI (seed + sampling);
                             paired TRACE-MoE minus baseline difference with the same intervals.
  nih_per_finding_ci.csv     the same on NIH ChestX-ray14 with patient-level clusters.
  iu_macro_all_models_ci.csv / nih_macro_all_models_ci.csv  macro AUROC of every model with seed SD, sampling CI and
                             paired differences from TRACE-MoE (seed-paired t interval and cluster bootstrap).
  conformal_per_finding.csv  positive-case coverage per finding: seed mean/SD/range, exact (Clopper-Pearson) 95% CI for
                             a single test set at the seed-mean coverage, and the 2.5-97.5% range of realised coverage
                             implied by the number of calibration positives (Beta(k, n+1-k)).
"""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
NIH_TAG = sys.argv[3] if len(sys.argv) > 3 else "pair"
NIH_SUFFIX = sys.argv[4] if len(sys.argv) > 4 else ""
SEEDS = [42, 7, 123, 2024, 31337]
B = 1000; ALPHA = 0.1
LABELS = json.load(open(ROOT / "data_info.json"))["labels"]
NIH7 = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Edema", "Nodule", "Emphysema", "Hernia"]


def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(path, keys=("p", "Y", "M", "pid")):
    z = np.load(path, allow_pickle=True); return {k: z[k] for k in keys}


def boot_idx(pids, rng, nb=None):
    u, inv = np.unique(pids, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(u))]
    for _ in range(nb or B):
        pick = rng.integers(0, len(u), len(u))
        yield np.concatenate([groups[g] for g in pick])


def per_finding(runs_a, runs_b, labels, pids, name_a, name_b, seed=0, nb=None):
    """runs_*: list over seeds of dicts with p, Y, M aligned on the same images."""
    rng = np.random.default_rng(seed); C = len(labels)
    def aucs(run, idx):
        Y, M, P = run["Y"][idx], run["M"][idx], run["p"][idx]
        return np.array([auc(Y[M[:, c] > 0, c], P[M[:, c] > 0, c]) for c in range(C)])
    full = idx_all = np.arange(len(pids))
    A = np.array([aucs(r, full) for r in runs_a]); Bm = np.array([aucs(r, full) for r in runs_b])
    bs_a, bs_b, tot_a, tot_d = [], [], [], []
    for idx in boot_idx(pids, rng, nb):
        a = np.array([aucs(r, idx) for r in runs_a]); b = np.array([aucs(r, idx) for r in runs_b])
        bs_a.append(np.nanmean(a, 0)); bs_b.append(np.nanmean(b, 0))
        s = rng.integers(0, len(runs_a)); tot_a.append(a[s]); tot_d.append(a[s] - b[s])
    bs_a, bs_b, tot_a, tot_d = map(np.array, (bs_a, bs_b, tot_a, tot_d))
    rows = []
    def add(lbl, a_seed, b_seed, ba, bb, ta, td, n_pos):
        d_seed = a_seed - b_seed; bd = ba - bb
        q = lambda v: np.nanpercentile(v, [2.5, 97.5])
        rows.append({"finding": lbl, "n_pos": n_pos,
                     f"{name_a}_AUROC": np.nanmean(a_seed), f"{name_a}_seed_SD": np.nanstd(a_seed, ddof=1),
                     f"{name_a}_sampling_CI_lo": q(ba)[0], f"{name_a}_sampling_CI_hi": q(ba)[1],
                     f"{name_a}_total_CI_lo": q(ta)[0], f"{name_a}_total_CI_hi": q(ta)[1],
                     f"{name_b}_AUROC": np.nanmean(b_seed), f"{name_b}_seed_SD": np.nanstd(b_seed, ddof=1),
                     "diff": np.nanmean(d_seed), "diff_seed_SD": np.nanstd(d_seed, ddof=1),
                     "diff_sampling_CI_lo": q(bd)[0], "diff_sampling_CI_hi": q(bd)[1],
                     "diff_total_CI_lo": q(td)[0], "diff_total_CI_hi": q(td)[1],
                     "diff_sampling_P(<=0)": float(np.mean(bd <= 0))})
    Y, M = runs_a[0]["Y"], runs_a[0]["M"]
    valid = [c for c in range(C) if not np.isnan(A[:, c]).any()]
    for c in valid:
        add(labels[c], A[:, c], Bm[:, c], bs_a[:, c], bs_b[:, c], tot_a[:, c], tot_d[:, c], int(Y[M[:, c] > 0, c].sum()))
    add("Macro", A[:, valid].mean(1), Bm[:, valid].mean(1), np.nanmean(bs_a[:, valid], 1), np.nanmean(bs_b[:, valid], 1),
        np.nanmean(tot_a[:, valid], 1), np.nanmean(tot_d[:, valid], 1), -1)
    return pd.DataFrame(rows)


SKIP = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else set()
if "iu" not in SKIP:
    tr = [load(ROOT / f"pair_seed{s}/trace/test_predictions.npz") for s in SEEDS]
    bl = [load(ROOT / f"pair_seed{s}/baseline/test_predictions.npz") for s in SEEDS]
    for r in tr + bl:
        assert (r["pid"].astype(str) == tr[0]["pid"].astype(str)).all()
    iu = per_finding(tr, bl, LABELS, tr[0]["pid"].astype(str), "TRACE", "Baseline")
    iu.to_csv(OUT / "iu_per_finding_ci.csv", index=False)
    print(iu.round(3).to_string())


if "nih" not in SKIP:
    # ---------- NIH (patient-level clusters) ----------
    nf = f"external_nih_chestxray14_test{NIH_SUFFIX}_predictions.npz"
    ntr = [load(ROOT / f"{NIH_TAG}_seed{s}/trace/{nf}") for s in SEEDS]
    nbl = [load(ROOT / f"pair_seed{s}/baseline/external_nih_chestxray14_test_predictions.npz") for s in SEEDS]
    NIHC = [LABELS.index(l) for l in NIH7]
    sub = lambda r: {k: (v[:, NIHC] if v.ndim == 2 else v) for k, v in r.items()}
    ntr, nbl = [sub(r) for r in ntr], [sub(r) for r in nbl]
    nih = per_finding(ntr, nbl, NIH7, nbl[0]["pid"].astype(str), "TRACE", "Baseline", seed=1, nb=300)
    nih.to_csv(OUT / "nih_per_finding_ci.csv", index=False)
    print(nih.round(3).to_string())


if "cp" not in SKIP:
    # ---------- conformal coverage per finding ----------
    di = json.load(open(ROOT / "data_info.json"))
    rows = []
    cps = [pd.read_csv(ROOT / f"pair_seed{s}/trace/conformal_standard_mondrian_CP.csv") for s in SEEDS]
    for i, l in enumerate(LABELS):
        cov = np.array([c.loc[i, "coverage_pos(sens_guarantee)"] for c in cps]); n = int(cps[0].loc[i, "n_pos"])
        ncal = int(di["positives"][l]["calib"]); k = math.ceil((ncal + 1) * (1 - ALPHA))
        x = int(round(cov.mean() * n))
        lo = 0.0 if x == 0 else stats.beta.ppf(0.025, x, n - x + 1); hi = 1.0 if x == n else stats.beta.ppf(0.975, x + 1, n - x)
        th = (np.nan, np.nan) if k > ncal else stats.beta.ppf([0.025, 0.975], k, ncal + 1 - k)
        rows.append({"finding": l, "n_test_pos": n, "n_cal_pos": ncal, "coverage_mean": cov.mean(), "coverage_SD": cov.std(ddof=1),
                     "coverage_min": cov.min(), "coverage_max": cov.max(), "exact_CI_lo": lo, "exact_CI_hi": hi,
                     "theory_realised_lo": th[0], "theory_realised_hi": th[1], "trivial_threshold": k > ncal,
                     "predict_rate_mean": np.mean([c.loc[i, "predict_rate"] for c in cps]),
                     "auto_accuracy_mean": np.nanmean([c.loc[i, "auto_accuracy"] for c in cps])})
    cf = pd.DataFrame(rows); cf.to_csv(OUT / "conformal_per_finding.csv", index=False)
    print(cf.round(3).to_string())

# ---------- macro AUROC of every comparator: seed SD vs cluster-level sampling CI ----------
def macro_table(runs, pids, cols, nb, seed, ref):
    def macro_auc(r, idx):
        Y, M, P = r["Y"][idx], r["M"][idx], r["p"][idx]
        return np.nanmean([auc(Y[M[:, c] > 0, c], P[M[:, c] > 0, c]) for c in cols])
    full = np.arange(len(pids)); rng = np.random.default_rng(seed)
    point = {m: np.array([macro_auc(r, full) for r in rs]) for m, rs in runs.items()}
    bs = {m: [] for m in runs}
    for idx in boot_idx(pids, rng, nb):
        for m, rs in runs.items():
            bs[m].append(np.mean([macro_auc(r, idx) for r in rs]))
    bs = {m: np.array(v) for m, v in bs.items()}; rows = []
    for m in runs:
        d_seed = point[ref] - point[m]; d_bs = bs[ref] - bs[m]
        rows.append({"model": m, "AUROC": point[m].mean(), "seed_SD": point[m].std(ddof=1),
                     "sampling_CI_lo": np.percentile(bs[m], 2.5), "sampling_CI_hi": np.percentile(bs[m], 97.5),
                     "diff_TRACE_minus": d_seed.mean(), "diff_seed_t_CI_lo": d_seed.mean() - stats.t.ppf(.975, 4) * d_seed.std(ddof=1) / np.sqrt(5),
                     "diff_seed_t_CI_hi": d_seed.mean() + stats.t.ppf(.975, 4) * d_seed.std(ddof=1) / np.sqrt(5),
                     "diff_sampling_CI_lo": np.percentile(d_bs, 2.5), "diff_sampling_CI_hi": np.percentile(d_bs, 97.5),
                     "diff_sampling_p_two_sided": min(1.0, 2 * min(np.mean(d_bs <= 0), np.mean(d_bs >= 0)))})
    return pd.DataFrame(rows)


if "macro" not in SKIP:
    MODELS = {"TRACE-MoE": ("pair", "trace"), "ConvNeXt-T baseline": ("pair", "baseline"),
              "TRACE-MoE w/o CF": ("trace_nocf", "trace"), "ViT-S/16": ("vit", "baseline"),
              "DenseNet-121": ("densenet", "baseline"), "Plain MoE": ("plain_moe", "plain_moe")}
    runs = {m: [load(ROOT / f"{t}_seed{s}/{k}/test_predictions.npz") for s in SEEDS] for m, (t, k) in MODELS.items()}
    mt = macro_table(runs, runs["TRACE-MoE"][0]["pid"].astype(str), range(len(LABELS)), None, 2, "TRACE-MoE")
    mt.to_csv(OUT / "iu_macro_all_models_ci.csv", index=False); print(mt.round(4).to_string())

# ---------- NIH macro AUROC (7 shared findings), retrained TRACE-MoE runs with the null metadata token ----------
if "nihmacro" not in SKIP:
    ext = "external_nih_chestxray14_test{}_predictions.npz"
    MODELS = {"TRACE-MoE (null metadata)": (NIH_TAG, "trace", NIH_SUFFIX),
              "TRACE-MoE (recorded metadata)": (NIH_TAG, "trace", ""),
              "TRACE-MoE w/o CF (null metadata)": ("r3_nocf", "trace", NIH_SUFFIX),
              "TRACE-MoE w/o CF (recorded metadata)": ("r3_nocf", "trace", ""),
              "ConvNeXt-T baseline": ("pair", "baseline", ""), "ViT-S/16": ("vit", "baseline", ""),
              "DenseNet-121": ("densenet", "baseline", ""), "Plain MoE": ("plain_moe", "plain_moe", "")}
    runs = {m: [load(ROOT / f"{t}_seed{s}/{k}" / ext.format(x)) for s in SEEDS] for m, (t, k, x) in MODELS.items()}
    pids = runs["ConvNeXt-T baseline"][0]["pid"].astype(str)
    for rs in runs.values():
        for r in rs:
            assert (r["pid"].astype(str) == pids).all()
    mt = macro_table(runs, pids, [LABELS.index(l) for l in NIH7], 300, 4, "TRACE-MoE (null metadata)")
    mt.to_csv(OUT / "nih_macro_all_models_ci.csv", index=False); print(mt.round(4).to_string())

# ---------- NIH subgroups, same runs as the NIH macro table (TRACE-MoE and w/o CF: retrained, null metadata) ----------
if "nihsub" not in SKIP:
    from sklearn.metrics import roc_auc_score
    ext = "external_nih_chestxray14_test{}_predictions.npz"
    MODELS = {"DenseNet-121": ("densenet", "baseline", ""), "Plain MoE": ("plain_moe", "plain_moe", ""),
              "ViT-S/16": ("vit", "baseline", ""), "ConvNeXt-T baseline": ("pair", "baseline", ""),
              "TRACE-MoE w/o CF": ("r3_nocf", "trace", NIH_SUFFIX), "TRACE-MoE": (NIH_TAG, "trace", NIH_SUFFIX)}
    cols = [LABELS.index(l) for l in NIH7]; rows = []
    for m, (t, k, x) in MODELS.items():
        for s in SEEDS:
            z = np.load(ROOT / f"{t}_seed{s}/{k}" / ext.format(x), allow_pickle=True)
            Y, P, M, meta, dec = z["Y"], z["p"], z["M"], z["meta"], z["dec"]
            age = meta[:, 0]
            groups = {"Male": meta[:, 1] == 1, "Female": meta[:, 2] == 1, "Age<40": age < .4,
                      "Age40-59": (age >= .4) & (age < .6), "Age>=60": age >= .6, "PA": meta[:, 3] == 1, "AP": meta[:, 4] == 1}
            for g, kk in groups.items():
                au = np.mean([roc_auc_score(Y[kk & (M[:, c] > 0), c], P[kk & (M[:, c] > 0), c]) for c in cols
                              if 0 < Y[kk & (M[:, c] > 0), c].sum() < (kk & (M[:, c] > 0)).sum()])
                rows.append({"model": m, "seed": s, "group": g, "n": int(kk.sum()), "AUROC": au,
                             "defer": float((dec[kk][:, cols] > 0).mean())})
    sub = pd.DataFrame(rows)
    out = sub.groupby(["model", "group"], sort=False).agg(n=("n", "first"), AUROC=("AUROC", "mean"),
                                                          AUROC_SD=("AUROC", "std"), defer=("defer", "mean")).reset_index()
    out.to_csv(OUT / "nih_subgroups_same_runs.csv", index=False)
    print(out.pivot(index="group", columns="model", values="AUROC").round(3).to_string())
    print(out[out.model == "TRACE-MoE"][["group", "defer"]].round(3).to_string())
