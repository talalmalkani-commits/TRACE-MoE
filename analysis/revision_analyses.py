"""Revision analyses for the AIIM resubmission, computed from the saved run outputs.

Usage: python analysis/revision_analyses.py <runs_root> <out_dir>
<runs_root> holds <tag>_seed<s>/<kind>/test_predictions.npz (+ conformal csv) and analysis_{xai,unc,bbox_asym}/.

Produces:
  per_finding_full.csv        counts + AUROC/AUPRC/sens/spec/F1/ECE/coverage/automation per finding (mean, SD over seeds)
  effect_sizes.csv            paired seed differences vs TRACE-MoE (mean, 95% t-CI, Cohen's dz, paired t p, wins)
  uncertainty_methods.csv     head-MC vs encoder-MC vs TTA vs deep ensemble: AUROC, ECE, AURC, error-detection AUROC,
                              risk at matched coverage, coverage at matched risk
  xai_faithfulness.csv        gate / Grad-CAM / IG vs logit drops for every perturbation and control (overall)
  xai_faithfulness_per_finding.csv
  xai_controls_wilcoxon.csv   top-region drop vs random-location and anatomically mismatched controls
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 7, 123, 2024, 31337]
MODELS = {"TRACE-MoE": ("pair", "trace"), "ConvNeXt-T baseline": ("pair", "baseline"),
          "TRACE-MoE w/o CF losses": ("trace_nocf", "trace"), "DenseNet-121": ("densenet", "baseline"),
          "Plain MoE": ("plain_moe", "plain_moe"), "ViT-S/16": ("vit", "baseline")}
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))
LABELS = json.load(open(ROOT / "data_info.json"))["labels"]


def load(model, seed):
    tag, kind = MODELS[model]; d = ROOT / f"{tag}_seed{seed}" / kind
    f = d / "test_predictions.npz"
    if not f.exists():
        return None
    z = dict(np.load(f, allow_pickle=True)); z["dir"] = d
    return z


def ece(y, p, bins=15):
    e = np.linspace(0, 1 + 1e-9, bins + 1); idx = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    return sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any())


def f1_th(y, p):
    if y.sum() == 0:
        return 0.5
    cand = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
    f1 = [2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + y.sum(), 1) for t in cand]
    return cand[int(np.argmax(f1))]


def macro(Y, M, P, fn):
    v = [fn(Y[M[:, c] > 0, c], P[M[:, c] > 0, c]) for c in range(Y.shape[1]) if 0 < Y[M[:, c] > 0, c].sum() < (M[:, c] > 0).sum()]
    return float(np.mean(v))


def macro_f1(Y, M, P, th):
    return float(np.mean([2 * ((P[:, c] >= th[c]) & (Y[:, c] == 1)).sum() / max((P[:, c] >= th[c]).sum() + Y[:, c].sum(), 1)
                          for c in range(Y.shape[1])]))


# ---------------- A. per-finding table ----------------
rows = []
for model in ["TRACE-MoE", "ConvNeXt-T baseline"]:
    for s in SEEDS:
        z = load(model, s)
        if z is None:
            continue
        cp = pd.read_csv(z["dir"] / "conformal_standard_mondrian_CP.csv").set_index("label")
        for c, l in enumerate(LABELS):
            k = z["M"][:, c] > 0; y, p = z["Y"][k, c], z["p"][k, c]; yh = p >= z["th"][c]
            tp, fp, fn, tn = (yh & (y == 1)).sum(), (yh & (y == 0)).sum(), (~yh & (y == 1)).sum(), (~yh & (y == 0)).sum()
            r = cp.loc[l]
            rows.append({"model": model, "seed": s, "finding": l, "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                         "n_cal_pos": int(z["Y_cal"][:, c].sum()), "AUROC": roc_auc_score(y, p),
                         "AUPRC": average_precision_score(y, p), "Sensitivity": tp / max(tp + fn, 1),
                         "Specificity": tn / max(tn + fp, 1), "F1": 2 * tp / max(2 * tp + fp + fn, 1), "ECE": ece(y, p),
                         "coverage_pos": r["coverage_pos(sens_guarantee)"], "predict_rate": r.predict_rate,
                         "review_rate": r.review_rate, "abstain_rate": r.abstain_rate, "auto_accuracy": r.auto_accuracy,
                         "n_auto": int(round(r.predict_rate * k.sum())), "auto_FNR": r.auto_FNR})
PF = pd.DataFrame(rows); PF.to_csv(OUT / "per_finding_seeds.csv", index=False)
num = [c for c in PF.columns if c not in ("model", "seed", "finding")]
agg = PF.groupby(["model", "finding"])[num].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]; agg.reset_index().to_csv(OUT / "per_finding_full.csv", index=False)

# ---------------- B. effect sizes (paired over seeds) ----------------
summ = {}
for model in MODELS:
    for s in SEEDS:
        z = load(model, s)
        if z is None:
            continue
        sj = json.load(open(z["dir"] / "summary.json"))
        summ[(model, s)] = {"AUROC": sj["macro_AUROC"], "F1": sj["macro_F1"], "AUPRC": sj["macro_AUPRC"],
                            "ECE": sj["calibration_scaled"]["ECE"]}
rows = []
for comp in [m for m in MODELS if m != "TRACE-MoE"]:
    for met in ["AUROC", "F1", "AUPRC", "ECE"]:
        sd = [s for s in SEEDS if (comp, s) in summ and ("TRACE-MoE", s) in summ]
        if len(sd) < 2:
            continue
        d = np.array([summ[("TRACE-MoE", s)][met] - summ[(comp, s)][met] for s in sd])
        se = d.std(ddof=1) / np.sqrt(len(d)); tq = stats.t.ppf(0.975, len(d) - 1)
        rows.append({"comparator": comp, "metric": met, "n_seeds": len(d), "TRACE_mean": np.mean([summ[("TRACE-MoE", s)][met] for s in sd]),
                     "comp_mean": np.mean([summ[(comp, s)][met] for s in sd]), "diff_mean": d.mean(), "diff_CI_low": d.mean() - tq * se,
                     "diff_CI_high": d.mean() + tq * se, "cohen_dz": d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
                     "paired_t_p": stats.ttest_rel([summ[("TRACE-MoE", s)][met] for s in sd], [summ[(comp, s)][met] for s in sd]).pvalue,
                     "trace_better_seeds": int((d > 0).sum() if met != "ECE" else (d < 0).sum())})
pd.DataFrame(rows).to_csv(OUT / "effect_sizes.csv", index=False)


# ---------------- C/E. uncertainty methods ----------------
def fit_T(Zs, Y, M):
    T = np.ones(Y.shape[1])
    for c in range(Y.shape[1]):
        k = M[:, c] > 0
        if Y[k, c].sum() == 0:
            continue
        def nll(lt):
            p = np.clip(sig(Zs[:, k, c] / np.exp(lt)).mean(0), 1e-7, 1 - 1e-7)
            return -np.mean(Y[k, c] * np.log(p) + (1 - Y[k, c]) * np.log(1 - p))
        T[c] = np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)
    return T


def selective(Y, M, P, th, U):
    """U = uncertainty (higher = less confident). Returns AURC, error-detection AUROC, risk@cov, cov@risk (macro)."""
    out = {"AURC": [], "errAUROC": [], "risk@80": [], "risk@90": [], "cov@risk05": [], "cov@risk10": []}
    for c in range(Y.shape[1]):
        k = M[:, c] > 0; err = ((P[k, c] >= th[c]) != (Y[k, c] == 1)).astype(float); u = U[k, c]
        o = np.argsort(u, kind="stable"); risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1); cov = np.arange(1, len(o) + 1) / len(o)
        out["AURC"].append(risk.mean())
        out["errAUROC"].append(roc_auc_score(err, u) if 0 < err.sum() < len(err) else np.nan)
        for q in (80, 90):
            out[f"risk@{q}"].append(risk[int(np.ceil(q / 100 * len(o))) - 1])
        for r in (0.05, 0.10):
            ok = np.where(risk <= r)[0]; out[f"cov@risk{int(r * 100):02d}"].append(cov[ok.max()] if len(ok) else 0.0)
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def describe(name, model, Y, M, P, th, U, extra=None):
    r = {"method": name, "model": model, "macro_AUROC": macro(Y, M, P, roc_auc_score), "macro_F1": macro_f1(Y, M, P, th),
         "ECE": float(np.mean([ece(Y[M[:, c] > 0, c], P[M[:, c] > 0, c]) for c in range(Y.shape[1])]))}
    r.update(selective(Y, M, P, th, U)); r.update(extra or {}); return r


rows = []
for model in ["TRACE-MoE", "ConvNeXt-T baseline"]:
    Z = [load(model, s) for s in SEEDS]; Z = [z for z in Z if z is not None]
    if not Z:
        continue
    z = Z[0]; Y, M = z["Y"], z["M"]
    msp = lambda P: -np.maximum(P, 1 - P)
    # head-only MC (main pipeline), per seed then averaged
    hm = [describe("Head MC dropout (MSP)", model, zz["Y"], zz["M"], zz["p"], zz["th"], msp(zz["p"])) for zz in Z]
    he = [describe("Head MC dropout (epistemic)", model, zz["Y"], zz["M"], zz["p"], zz["th"], zz["epi"]) for zz in Z]
    for lst in (hm, he):
        d = pd.DataFrame(lst); r = d.mean(numeric_only=True).to_dict(); r.update(method=lst[0]["method"], model=model, n=len(lst)); rows.append(r)
    # deep ensemble across seeds
    if len(Z) >= 2:
        Pt = np.stack([zz["p"] for zz in Z]); Pv = np.stack([zz["p_val"] for zz in Z])
        Pe, Pve = Pt.mean(0), Pv.mean(0)
        th = np.array([f1_th(z["Y_val"][z["M_val"][:, c] > 0, c], Pve[z["M_val"][:, c] > 0, c]) for c in range(len(LABELS))])
        rows.append({**describe("Deep ensemble (MSP)", model, Y, M, Pe, th, msp(Pe)), "n": len(Z)})
        rows.append({**describe("Deep ensemble (seed variance)", model, Y, M, Pe, th, Pt.var(0)), "n": len(Z)})
    # encoder-level MC and TTA (seed-42 checkpoint)
    f = ROOT / "analysis_unc" / f"unc_{'trace' if model == 'TRACE-MoE' else 'baseline'}.npz"
    if f.exists():
        u = np.load(f)
        for mode, lab in [("encoder_mc", "Encoder+head MC (stochastic depth)"), ("tta", "Test-time augmentation")]:
            T = fit_T(u[f"val_{mode}"], u["val_Y"], u["val_M"])
            pt = sig(u[f"test_{mode}"] / T[None, None]); P = pt.mean(0); pv = sig(u[f"val_{mode}"] / T[None, None]).mean(0)
            th = np.array([f1_th(u["val_Y"][u["val_M"][:, c] > 0, c], pv[u["val_M"][:, c] > 0, c]) for c in range(len(LABELS))])
            rows.append({**describe(f"{lab} (MSP)", model, u["test_Y"], u["test_M"], P, th, msp(P)), "n": 1})
            rows.append({**describe(f"{lab} (variance)", model, u["test_Y"], u["test_M"], P, th, pt.var(0)), "n": 1})
pd.DataFrame(rows).to_csv(OUT / "uncertainty_methods.csv", index=False)

# ---------------- F. XAI faithfulness ----------------
XD = ROOT / "analysis_xai"
if XD.exists():
    rows, per, wil = [], [], []
    names = {"trace": "TRACE-MoE", "nocf": "TRACE-MoE w/o CF losses", "baseline": "ConvNeXt-T baseline"}
    for key, mname in names.items():
        f = XD / f"xai_{key}.npz"
        if not f.exists():
            continue
        a = np.load(f, allow_pickle=True); P = sig(a["z0"] / a["T"][None]); pos = P >= a["th"][None]
        expl = {"Gate": a["gate"], "Grad-CAM": a["gc_share"], "Integrated Gradients": a["ig_share"]}
        if key == "baseline":
            expl.pop("Gate")
        drops = [k for k in a.files if k.startswith("D_")]
        for en, E in expl.items():
            for dk in drops:
                D = a[dk]; g, d = E[pos], D[pos]; ok = ~np.isnan(g).any(1); g, d = g[ok], d[ok]
                rho, p = stats.spearmanr(g.ravel(), d.ravel())
                agree = (g.argmax(1) == d.argmax(1))
                rows.append({"model": mname, "explanation": en, "perturbation": dk[2:], "n_pairs": len(g), "spearman": rho, "p": p,
                             "top_region_agreement": agree.mean(), "binom_p_vs_1/3": stats.binomtest(int(agree.sum()), len(agree), 1 / 3, alternative="greater").pvalue})
                if dk == "D_blur33":
                    for c, l in enumerate(LABELS):
                        kk = pos[:, c] & ~np.isnan(E[:, c]).any(1)
                        if kk.sum() > 5:
                            per.append({"model": mname, "explanation": en, "finding": l, "n": int(kk.sum()),
                                        "spearman": stats.spearmanr(E[kk, c].ravel(), D[kk, c].ravel())[0],
                                        "top_region_agreement": float((E[kk, c].argmax(1) == D[kk, c].argmax(1)).mean())})
            # controls: drop at the top-explained region, real mask vs random-location vs mismatched mask (all blur33)
            g = E[pos]; ok = ~np.isnan(g).any(1); top = g[ok].argmax(1); ii = np.arange(ok.sum())
            real = a["D_blur33"][pos][ok][ii, top]
            for ctrl in ["D_rand", "D_mismatch"]:
                cd = a[ctrl][pos][ok][ii, top]
                wil.append({"model": mname, "explanation": en, "control": ctrl[2:], "n": len(real), "median_real": np.median(real),
                            "median_control": np.median(cd), "ratio_of_means": real.mean() / cd.mean() if cd.mean() != 0 else np.nan,
                            "wilcoxon_p": stats.wilcoxon(real, cd).pvalue})
    pd.DataFrame(rows).to_csv(OUT / "xai_faithfulness.csv", index=False)
    pd.DataFrame(per).to_csv(OUT / "xai_faithfulness_per_finding.csv", index=False)
    pd.DataFrame(wil).to_csv(OUT / "xai_controls_wilcoxon.csv", index=False)
print("written to", OUT)
