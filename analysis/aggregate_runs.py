"""Aggregate TRACE-MoE Kaggle outputs (layout: <root>/<tag>_seed<s>/<kind>/...) into paper tables.
usage: python agg.py <root> <outdir>"""
import sys, json, glob, os, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

root, outd = Path(sys.argv[1]), Path(sys.argv[2]); outd.mkdir(parents=True, exist_ok=True)
info = json.load(open(root / "data_info.json")) if (root / "data_info.json").exists() else {}
LAB = info.get("labels")


def runs():
    for d in sorted(root.glob("*_seed*/*/summary.json")):
        tag, seed = re.match(r"(.+)_seed(\d+)", d.parent.parent.name).groups()
        yield tag, int(seed), d.parent.name, d.parent


def name(tag, kind):
    return {("pair", "baseline"): "ConvNeXt-T baseline", ("pair", "trace"): "TRACE-MoE",
            ("trace_nocf", "trace"): "TRACE-MoE w/o CF losses", ("densenet", "baseline"): "DenseNet-121",
            ("plain_moe", "plain_moe"): "Plain MoE", ("vit", "baseline"): "ViT-S/16"}.get((tag, kind), f"{tag}/{kind}")


def msd(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else (f"{x.mean():.3f}" if len(x) else "")


def sens_at_spec(yv, pv, yt, pt, spec=0.9):
    """threshold from validation negatives at target specificity, applied to test"""
    t = np.quantile(pv[yv == 0], spec)
    return ((pt >= t) & (yt == 1)).sum() / max((yt == 1).sum(), 1), ((pt < t) & (yt == 0)).sum() / max((yt == 0).sum(), 1)


def net_benefit(y, p, thr):
    n = len(y); tp = ((p >= thr) & (y == 1)).sum(); fp = ((p >= thr) & (y == 0)).sum()
    return tp / n - fp / n * thr / (1 - thr)


rows, per_seed, dca, nih_rows, sub_rows, faith_rows, abl_rows, cor_rows, perf_rows = [], [], [], [], [], [], [], [], []
THR = np.round(np.arange(0.05, 0.51, 0.05), 2)
for tag, seed, kind, d in runs():
    s = json.load(open(d / "summary.json")); m = name(tag, kind)
    z = np.load(d / "test_predictions.npz", allow_pickle=True)
    pc = pd.read_csv(d / "per_class_metrics.csv")
    Y, P, Mk = z["Y"], z["p"], z["M"]
    C = Y.shape[1]
    ss = [sens_at_spec(z["Y_val"][:, c], z["p_val"][:, c], Y[:, c], P[:, c]) for c in range(C)]
    r = {"method": m, "seed": seed, "AUROC": s["macro_AUROC"], "AUPRC": s["macro_AUPRC"], "F1": s["macro_F1"],
         "Sens": pc.Sensitivity.mean(), "Spec": pc.Specificity.mean(),
         "Sens@Spec90": np.mean([a for a, b in ss]), "Spec@Spec90": np.mean([b for a, b in ss]),
         "ECE": s["calibration_scaled"]["ECE"], "ECE_raw": s["calibration_raw"]["ECE"], "Brier": s["calibration_scaled"]["Brier"],
         "AURC": s["AURC_MSP"], "AURC_ev": s["AURC_evidence"]}
    cpn = "evidence_adaptive_CP" if "evidence_adaptive_CP" in s else "standard_mondrian_CP"
    cp = s[cpn]
    r.update({"CP_cov_pos": cp["macro_coverage_pos"], "CP_min_cov_pos": cp["min_class_coverage_pos"], "Predict": cp["predict_rate"],
              "Review": cp["review_rate"], "Abstain": cp["abstain_rate"], "AutoAcc": cp["auto_accuracy"],
              "Study_PREDICT": cp["study_level"].get("PREDICT", 0), "Study_REVIEW": cp["study_level"].get("REVIEW", 0),
              "Study_ABSTAIN": cp["study_level"].get("ABSTAIN", 0), "lambda": cp["lambda"]})
    if "standard_mondrian_CP" in s and cpn != "standard_mondrian_CP":
        r.update({"stdCP_cov_pos": s["standard_mondrian_CP"]["macro_coverage_pos"], "stdCP_Predict": s["standard_mondrian_CP"]["predict_rate"]})
    if "faithfulness" in s:
        f = s["faithfulness"]; r.update({"faith_rho": f["spearman_gate_vs_logit_drop"], "faith_top": f["top_region_agreement"], "faith_n": f["n_pairs"]})
    if "macro_AUROC_gain_vs_baseline" in s:
        r.update({"dAUROC_vs_base": s["macro_AUROC_gain_vs_baseline"], "n_sig_holm": s["n_classes_sig_holm"]})
    rows.append(r)
    for _, q in pc.iterrows():
        perf_rows.append({"method": m, "seed": seed, **q.to_dict()})
    for t in THR:
        dca.append({"method": m, "seed": seed, "thr": t, "NB": np.mean([net_benefit(Y[:, c], P[:, c], t) for c in range(C)]),
                    "NB_all": np.mean([net_benefit(Y[:, c], np.ones(len(Y)), t) for c in range(C)])})
    if "faith_D" in z.files:
        G, D, Pp, Dr, Ds = z["faith_G"], z["faith_D"], z["faith_P"], z["faith_Drand"], z["faith_Dsham"]
        th = z["th"]; pos = Pp >= th[None]
        top = G.argmax(-1)  # N,C
        dtop = np.take_along_axis(D, top[..., None], -1)[..., 0][pos]
        drand = np.take_along_axis(Dr, top[..., None], -1)[..., 0][pos]
        dsh = Ds[pos]
        faith_rows.append({"method": m, "seed": seed, "n_pairs": int(pos.sum()), "drop_top": dtop.mean(), "drop_randloc": drand.mean(),
                           "drop_sham": dsh.mean(), "ratio_top_vs_rand": dtop.mean() / max(abs(drand.mean()), 1e-9),
                           "wilcoxon_p_top_vs_rand": stats.wilcoxon(dtop, drand).pvalue if len(dtop) > 10 else np.nan,
                           "wilcoxon_p_top_vs_sham": stats.wilcoxon(dtop, dsh).pvalue if len(dtop) > 10 else np.nan})
    if "ablation" in z.files:
        for a in json.loads(str(z["ablation"])):
            abl_rows.append({"method": m, "seed": seed, **a})
    if "corruptions" in z.files:
        cor_rows.append({"method": m, "seed": seed, **json.loads(str(z["corruptions"]))})
    e = d / "external_nih_chestxray14_test_predictions.npz"
    if e.exists():
        x = np.load(e, allow_pickle=True); Yn, Pn, Mn, meta, dec = x["Y"], x["p"], x["M"], x["meta"], x["dec"]
        cols = [c for c in range(C) if (Mn[:, c] > 0).any() and 0 < Yn[Mn[:, c] > 0, c].sum()]
        def mauc(k):
            return np.mean([roc_auc_score(Yn[k & (Mn[:, c] > 0), c], Pn[k & (Mn[:, c] > 0), c]) for c in cols
                            if 0 < Yn[k & (Mn[:, c] > 0), c].sum() < (k & (Mn[:, c] > 0)).sum()])
        def cov(k):
            return np.nanmean([((dec[k, c] != 0) | (Pn[k, c] >= 0)).mean() for c in cols])  # placeholder (overwritten below)
        allk = np.ones(len(Yn), bool)
        dd = dec[:, cols]; study = np.where((dd == 2).any(1), 2, np.where((dd == 1).any(1), 1, 0))
        nih_rows.append({"method": m, "seed": seed, "n": len(Yn), "AUROC": mauc(allk),
                         "Predict": (dd == 0).mean(), "Review": (dd == 1).mean(), "Abstain": (dd == 2).mean(),
                         "Study_PREDICT": (study == 0).mean(), "Study_REVIEW": (study == 1).mean(), "Study_ABSTAIN": (study == 2).mean(),
                         **{f"AUROC_{LAB[c] if LAB else c}": roc_auc_score(Yn[Mn[:, c] > 0, c], Pn[Mn[:, c] > 0, c]) for c in cols}})
        age = meta[:, 0]
        for g, k in {"Male": meta[:, 1] == 1, "Female": meta[:, 2] == 1, "Age<40": age < .4, "Age40-59": (age >= .4) & (age < .6),
                     "Age>=60": age >= .6, "PA": meta[:, 3] == 1, "AP": meta[:, 4] == 1}.items():
            if k.sum() < 50:
                continue
            sub_rows.append({"method": m, "seed": seed, "group": g, "n": int(k.sum()), "AUROC": mauc(k),
                             "defer": (dd[k] > 0).mean()})

R = pd.DataFrame(rows); R.to_csv(outd / "runs_all.csv", index=False)


def summ(df, by, cols):
    out = []
    for k, g in df.groupby(by, sort=False):
        out.append({**dict(zip(by if isinstance(by, list) else [by], k if isinstance(k, tuple) else [k])), "n_seeds": g.seed.nunique(),
                    **{c: msd(g[c]) for c in cols if c in g}})
    return pd.DataFrame(out)


main_cols = ["AUROC", "AUPRC", "F1", "Sens", "Spec", "Sens@Spec90", "Spec@Spec90", "ECE", "Brier", "AURC", "AURC_ev",
             "CP_cov_pos", "CP_min_cov_pos", "Predict", "Review", "Abstain", "AutoAcc", "Study_PREDICT", "Study_REVIEW",
             "Study_ABSTAIN", "stdCP_cov_pos", "stdCP_Predict", "faith_rho", "faith_top", "dAUROC_vs_base"]
T1 = summ(R, "method", main_cols); T1.to_csv(outd / "table_main_mean_sd.csv", index=False)

# paired seed-level differences TRACE vs others (same seed)
pair = []
tr = R[R.method == "TRACE-MoE"].set_index("seed")
for m in R.method.unique():
    if m == "TRACE-MoE":
        continue
    o = R[R.method == m].set_index("seed"); common = tr.index.intersection(o.index)
    for c in ["AUROC", "F1", "Sens", "Sens@Spec90", "ECE", "AURC"]:
        dlt = (tr.loc[common, c] - o.loc[common, c]).values
        pair.append({"vs": m, "metric": c, "n_seeds": len(common), "mean_diff": dlt.mean() if len(dlt) else np.nan,
                     "sd": dlt.std(ddof=1) if len(dlt) > 1 else np.nan, "n_positive": int((dlt > 0).sum()),
                     "paired_t_p": stats.ttest_rel(tr.loc[common, c], o.loc[common, c]).pvalue if len(common) > 2 else np.nan})
pd.DataFrame(pair).to_csv(outd / "paired_seed_diffs.csv", index=False)

if perf_rows:
    PF = pd.DataFrame(perf_rows)
    PF.groupby(["method", "label"])[["AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "n_pos"]].mean().reset_index().to_csv(outd / "per_finding_mean.csv", index=False)
if dca:
    pd.DataFrame(dca).groupby(["method", "thr"])[["NB", "NB_all"]].mean().reset_index().to_csv(outd / "decision_curve.csv", index=False)
for nm, rr in [("nih", nih_rows), ("nih_subgroups", sub_rows), ("faithfulness_controls", faith_rows), ("ablations", abl_rows), ("corruptions", cor_rows)]:
    if rr:
        df = pd.DataFrame(rr); df.to_csv(outd / f"{nm}_all.csv", index=False)
        by = ["method", "group"] if nm == "nih_subgroups" else (["method", "variant"] if nm == "ablations" else "method")
        num = [c for c in df.columns if c not in ("method", "seed", "group", "variant") and np.issubdtype(df[c].dtype, np.number)]
        summ(df, by, num).to_csv(outd / f"{nm}_mean_sd.csv", index=False)
with open(outd / "README.txt", "w") as f:
    f.write(f"root={root}\nruns={len(R)}\nmethods={R.method.value_counts().to_dict()}\n")
print(T1.T.to_string())
