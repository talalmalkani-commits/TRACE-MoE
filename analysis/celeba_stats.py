"""CelebA statistics for the Machine Learning journal version.
Set CELEBA_IDENTITY_FILE=<identity_CelebA.txt> for an identity-level cluster bootstrap (resamples test identities).

Usage: python analysis/celeba_stats.py <runs_root> <out_dir> [seeds, e.g. 42,7,123]
Expects <runs_root>/celeba_pair_seed<s>/{baseline,trace}, celeba_nocf_seed<s>/trace and celeba_norel_seed<s>/trace.

Outputs (out_dir)
  macro_models.csv        macro AUROC / F1 / AUPRC / ECE per model (mean, seed SD), image-bootstrap CI of the seed-averaged
                          macro AUROC, and TRACE-MoE minus model: seed-paired t interval, bootstrap CI and two-sided p.
  per_attribute_auroc.csv per attribute AUROC (seed mean) for every model and the TRACE-MoE minus baseline difference.
  faithfulness_runs.csv   per run: Spearman rho (gate vs logit drop), top-region agreement, mean drop for the top-gated
                          region, the same mask at a random shift and the sham (background) perturbation.
  faithfulness_per_attribute.csv  per attribute rho (seed mean) for each TRACE-MoE variant.
  semantic_regions.csv    for the 24 attributes with a known region: share of predicted-positive test images whose
                          top-gated regional expert is the known region, and share whose largest logit drop is there.
  conformal_per_attribute.csv  positive-case coverage per attribute (seed mean, range), calibration positives, the
                          2.5-97.5% Beta range of realised coverage, predict/review/abstain rates and automated accuracy.
  conformal_runs.csv      per run macro coverage, predict / review / abstain rates, selected lambda.
  ablation.csv            inference-time ablations (mean and SD over seeds of the change in macro AUROC and F1).
  corruptions.csv         macro AUROC under corruptions per model (seed mean).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [42, 7, 123]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 500
ALPHA = 0.1
LABELS = json.load(open(ROOT / "data_info.json"))["labels"]
GROUPS = {
    "EYE": ["Arched_Eyebrows", "Bags_Under_Eyes", "Bushy_Eyebrows", "Eyeglasses", "Narrow_Eyes"],
    "MTH": ["5_o_Clock_Shadow", "Big_Lips", "Double_Chin", "Goatee", "Mouth_Slightly_Open", "Mustache", "No_Beard",
            "Smiling", "Wearing_Lipstick"],
    "TOP": ["Bald", "Bangs", "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Receding_Hairline", "Straight_Hair",
            "Wavy_Hair", "Wearing_Hat"],
}
REGION_OF = {l: i for i, g in enumerate(["EYE", "MTH", "TOP"]) for l in GROUPS[g]}
MODELS = {"TRACE-MoE": ("celeba_pair", "trace"), "ConvNeXt-T baseline": ("celeba_pair", "baseline"),
          "TRACE-MoE w/o CF": ("celeba_nocf", "trace"), "TRACE-MoE w/o R0": ("celeba_norel", "trace")}


def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro_auc(Y, P):
    return np.nanmean([auc(Y[:, c], P[:, c]) for c in range(Y.shape[1])])


def macro_f1(Y, P, th):
    yh = P >= th[None]
    return np.mean([2 * (yh[:, c] & (Y[:, c] == 1)).sum() / max(yh[:, c].sum() + Y[:, c].sum(), 1) for c in range(Y.shape[1])])


def run_dir(model, s):
    tag, kind = MODELS[model]
    return ROOT / f"{tag}_seed{s}" / kind


runs = {m: [np.load(run_dir(m, s) / "test_predictions.npz", allow_pickle=True) for s in SEEDS]
        for m in MODELS if all((run_dir(m, s) / "test_predictions.npz").exists() for s in SEEDS)}
summ = {m: [json.load(open(run_dir(m, s) / "summary.json")) for s in SEEDS] for m in runs}
print("models with all seeds:", list(runs))
Y = runs["TRACE-MoE"][0]["Y"]
for m in runs:
    for r in runs[m]:
        assert (r["image_id"] == runs["TRACE-MoE"][0]["image_id"]).all()
N, C = Y.shape

# ---------------- discrimination ----------------
rng = np.random.default_rng(0)
boots = [rng.integers(0, N, N) for _ in range(B)]
A = {m: np.array([macro_auc(Y, r["p"]) for r in runs[m]]) for m in runs}
F1 = {m: np.array([macro_f1(Y, r["p"], r["th"]) for r in runs[m]]) for m in runs}
# bootstrap resamples as count weights: identical to indexing with `boots`, but vectorised over resamples
W = np.stack([np.bincount(b, minlength=N) for b in boots]).astype(np.float32)          # B x N
IDF = __import__("os").environ.get("CELEBA_IDENTITY_FILE")
if IDF:  # identity-level cluster bootstrap: resample identities, each image weighted by its identity's draw count
    ident = pd.read_csv(IDF, sep=" ", header=None, names=["image_id", "identity"]).set_index("image_id").identity
    _, inv = np.unique(ident.loc[runs["TRACE-MoE"][0]["image_id"]].values, return_inverse=True); NI = inv.max() + 1
    W = np.stack([np.bincount(rng.integers(0, NI, NI), minlength=NI)[inv] for _ in range(B)]).astype(np.float32)
    print("identity-level bootstrap over", NI, "test identities")


def boot_macro_auc(P):
    out = np.zeros(len(W))
    for c in range(C):
        o = np.argsort(P[:, c], kind="mergesort"); y = Y[o, c] == 1; Wo = W[:, o]
        Wp, Wn = Wo * y, Wo * ~y
        out += (Wp * np.cumsum(Wn, 1)).sum(1) / (Wp.sum(1) * Wn.sum(1))
    return out / C


def boot_macro_f1(P, th):
    yh = P >= th[None]; yy = Y == 1
    tp, pr, po = W @ (yh & yy).astype(np.float32), W @ yh.astype(np.float32), W @ yy.astype(np.float32)
    return (2 * tp / np.maximum(pr + po, 1)).mean(1)


BA = {m: np.mean([boot_macro_auc(r["p"]) for r in runs[m]], 0) for m in runs}
BF = {m: np.mean([boot_macro_f1(r["p"], r["th"]) for r in runs[m]], 0) for m in runs}
rows = []
for m in runs:
    s = summ[m]
    row = {"model": m, "macro_AUROC": A[m].mean(), "AUROC_seed_SD": A[m].std(ddof=1),
           "AUROC_boot_CI_low": np.percentile(BA[m], 2.5), "AUROC_boot_CI_high": np.percentile(BA[m], 97.5),
           "macro_F1": F1[m].mean(), "F1_seed_SD": F1[m].std(ddof=1),
           "macro_AUPRC": np.mean([x["macro_AUPRC"] for x in s]), "ECE": np.mean([x["calibration_scaled"]["ECE"] for x in s]),
           "seeds": len(SEEDS)}
    if m != "TRACE-MoE":
        for nm, V, BV in [("AUROC", A, BA), ("F1", F1, BF)]:
            d = V["TRACE-MoE"] - V[m]; n = len(d)
            h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            bd = BV["TRACE-MoE"] - BV[m]
            row.update({f"d{nm}": d.mean(), f"d{nm}_seed_CI_low": d.mean() - h, f"d{nm}_seed_CI_high": d.mean() + h,
                        f"d{nm}_seed_p": stats.ttest_1samp(d, 0).pvalue, f"d{nm}_seeds_positive": int((d > 0).sum()),
                        f"d{nm}_boot_CI_low": np.percentile(bd, 2.5), f"d{nm}_boot_CI_high": np.percentile(bd, 97.5),
                        f"d{nm}_boot_p": min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))})
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "macro_models.csv", index=False)
print(pd.DataFrame(rows).round(4).T.to_string())

pa = pd.DataFrame({"attribute": LABELS, "n_pos_test": Y.sum(0).astype(int), "prevalence": Y.mean(0)})
for m in runs:
    pa[m] = np.mean([[auc(Y[:, c], r["p"][:, c]) for c in range(C)] for r in runs[m]], 0)
if "ConvNeXt-T baseline" in runs:
    pa["delta_vs_baseline"] = pa["TRACE-MoE"] - pa["ConvNeXt-T baseline"]
pa["region"] = [["EYE", "MTH", "TOP"][REGION_OF[l]] if l in REGION_OF else "global" for l in LABELS]
pa.to_csv(OUT / "per_attribute_auroc.csv", index=False)

# ---------------- faithfulness ----------------
fr, fpa, sem = [], [], []
for m in [x for x in runs if x != "ConvNeXt-T baseline"]:
    per_attr = []
    for s, r in zip(SEEDS, runs[m]):
        G, D, Pp, th = r["faith_G"], r["faith_D"], r["faith_P"], r["th"]
        Dr, Ds = r["faith_Drand"], r["faith_Dsham"]
        pos = Pp >= th[None]
        g, d, dr = G[pos], D[pos], Dr[pos]
        top = g.argmax(1)
        rho = stats.spearmanr(g.ravel(), d.ravel())[0]
        dtop, drand, dsham = d[np.arange(len(d)), top], dr[np.arange(len(dr)), top], Ds[pos]
        fr.append({"model": m, "seed": s, "n_pairs": int(pos.sum()), "rho": rho,
                   "top_region_agreement": float((top == d.argmax(1)).mean()), "drop_top": dtop.mean(),
                   "drop_random": drand.mean(), "drop_sham": dsham.mean(),
                   "wilcoxon_top_vs_random_p": stats.wilcoxon(dtop, drand).pvalue})
        pr = []
        for c, l in enumerate(LABELS):
            k = pos[:, c]
            pr.append(stats.spearmanr(G[k, c].ravel(), D[k, c].ravel())[0] if k.sum() > 5 else np.nan)
        per_attr.append(pr)
        # semantic agreement on all predicted-positive test images (gate) and the faithfulness subset (drop)
        gate, P = r["gate"], r["p"]
        for l, reg in REGION_OF.items():
            c = LABELS.index(l); k = P[:, c] >= th[c]; kf = pos[:, c]
            sem.append({"model": m, "seed": s, "attribute": l, "region": ["EYE", "MTH", "TOP"][reg],
                        "n_pred_pos": int(k.sum()),
                        "gate_top_is_region": float((gate[k, c, 1:].argmax(1) == reg).mean()) if k.any() else np.nan,
                        "mean_gate_region": float(gate[k, c, 1 + reg].mean()) if k.any() else np.nan,
                        "mean_gate_global": float(gate[k, c, 0].mean()) if k.any() else np.nan,
                        "drop_top_is_region": float((D[kf, c].argmax(1) == reg).mean()) if kf.any() else np.nan})
    fpa.append(pd.Series(np.nanmean(per_attr, 0), index=LABELS, name=m))
pd.DataFrame(fr).to_csv(OUT / "faithfulness_runs.csv", index=False)
print(pd.DataFrame(fr).groupby("model").mean(numeric_only=True).round(3).to_string())
pd.concat(fpa, axis=1).rename_axis("attribute").to_csv(OUT / "faithfulness_per_attribute.csv")
S = pd.DataFrame(sem); S.to_csv(OUT / "semantic_regions_runs.csv", index=False)
S.groupby(["model", "attribute", "region"]).mean(numeric_only=True).reset_index().to_csv(OUT / "semantic_regions.csv", index=False)
print(S.groupby("model")[["gate_top_is_region", "drop_top_is_region", "mean_gate_region"]].mean().round(3).to_string())

# ---------------- conformal ----------------
cr, cpa = [], []
for m in runs:
    for s in SEEDS:
        d = run_dir(m, s)
        cp = pd.read_csv(d / ("conformal_evidence_adaptive_CP.csv" if (d / "conformal_evidence_adaptive_CP.csv").exists()
                              else "conformal_standard_mondrian_CP.csv"))
        sm = json.load(open(d / "summary.json"))
        key = "evidence_adaptive_CP" if "evidence_adaptive_CP" in sm else "standard_mondrian_CP"
        cr.append({"model": m, "seed": s, "lambda": sm[key]["lambda"], "macro_coverage_pos": sm[key]["macro_coverage_pos"],
                   "min_coverage_pos": sm[key]["min_class_coverage_pos"], "predict": sm[key]["predict_rate"],
                   "review": sm[key]["review_rate"], "abstain": sm[key]["abstain_rate"],
                   "auto_accuracy": sm[key]["auto_accuracy"]})
        cp["model"], cp["seed"] = m, s
        cpa.append(cp)
pd.DataFrame(cr).to_csv(OUT / "conformal_runs.csv", index=False)
print(pd.DataFrame(cr).groupby("model").mean(numeric_only=True).round(4).to_string())
CP = pd.concat(cpa)
t0 = runs["TRACE-MoE"][0]
ncal = (t0["Y_cal"] * t0["M_cal"]).sum(0).astype(int)
rows = []
for c, l in enumerate(LABELS):
    sub = CP[(CP.model == "TRACE-MoE") & (CP.label == l)]
    n = ncal[c]; k = int(np.ceil((n + 1) * (1 - ALPHA)))
    lo, hi = (stats.beta.ppf(0.025, k, n + 1 - k), stats.beta.ppf(0.975, k, n + 1 - k)) if k <= n else (1.0, 1.0)
    cov = sub["coverage_pos(sens_guarantee)"]
    rows.append({"attribute": l, "n_cal_pos": n, "n_test_pos": int(Y[:, c].sum()), "coverage_mean": cov.mean(),
                 "coverage_min": cov.min(), "coverage_max": cov.max(), "beta_low": lo, "beta_high": hi,
                 "beta_sd": float(np.sqrt(stats.beta.var(k, n + 1 - k))) if k <= n else 0.0,
                 "predict": sub.predict_rate.mean(), "review": sub.review_rate.mean(), "abstain": sub.abstain_rate.mean(),
                 "auto_accuracy": sub.auto_accuracy.mean(), "auto_FNR": sub.auto_FNR.mean()})
pd.DataFrame(rows).to_csv(OUT / "conformal_per_attribute.csv", index=False)

# ---------------- ablations and corruptions ----------------
ab = []
for s, r in zip(SEEDS, runs["TRACE-MoE"]):
    a = pd.DataFrame(json.loads(str(r["ablation"])))
    full = a[a.variant == "full"].iloc[0]
    a["dAUROC"], a["dF1"], a["seed"] = a.macro_AUROC - full.macro_AUROC, a.macro_F1 - full.macro_F1, s
    ab.append(a)
AB = pd.concat(ab)
AB.groupby("variant", sort=False).agg(dAUROC=("dAUROC", "mean"), dAUROC_sd=("dAUROC", "std"), dF1=("dF1", "mean"),
                                      dF1_sd=("dF1", "std"), AUROC_lower_in=("dAUROC", lambda v: int((v < 0).sum()))
                                      ).reset_index().to_csv(OUT / "ablation.csv", index=False)
co = {m: pd.DataFrame([json.loads(str(r["corruptions"])) for r in runs[m]]).mean() for m in runs}
pd.DataFrame(co).T.rename_axis("model").to_csv(OUT / "corruptions.csv")
print("done ->", OUT)
