"""Machine Learning journal revision: summaries of the revision runs (Kaggle trace-moe-mlj-cxr-rev and
trace-moe-mlj-celeba-rev). Usage: python analysis/mlj_revision_merge.py <cxr_rev_root> <celeba_rev_root>
  <cxr_rev_root>/trace_moe_vindr/vindr_{pair,nocf}_seed*/...   VinDr-CXR runs (3 seeds)
  <cxr_rev_root>/trace_moe_iu/analysis_xai_seeds/              IU-CXR perturbation suite on the five retrained seeds
  <celeba_rev_root>/trace_moe/celeba_*_seed{2024,31337}/        extra CelebA seeds (with prior / matched-donor controls)
Writes results/mlj_revision/ (or $MERGE_OUT; VinDr seeds from $MERGE_SEEDS) {vindr_*,iu_xai_allseeds*,cost_table,mask_controls}.csv"""
import os, sys, json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from scipy.stats import rankdata
CX, CB = Path(sys.argv[1]), Path(sys.argv[2]); OUT = Path(os.environ.get("MERGE_OUT", "results/mlj_revision")); OUT.mkdir(parents=True, exist_ok=True)
sig = lambda z: 1 / (1 + np.exp(-z)); rng = np.random.default_rng(0); B = 1000

def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def boot_macro_auc(Y, P, W):
    out = np.zeros(len(W)); C = Y.shape[1]
    for c in range(C):
        o = np.argsort(P[:, c], kind="mergesort"); y = Y[o, c] == 1; Wo = W[:, o]; Wp, Wn = Wo * y, Wo * ~y
        out += (Wp * np.cumsum(Wn, 1)).sum(1) / (Wp.sum(1) * Wn.sum(1))
    return out / C

def faith(G, D, pos):
    g, d = G[pos], D[pos]; lab = np.where(pos)[1]
    gc, dc = g.copy(), d.copy()
    for c in np.unique(lab):
        k = lab == c; gc[k] -= g[k].mean(0); dc[k] -= d[k].mean(0)
    top = g.argmax(1); ii = np.arange(len(g))
    return dict(n_pairs=int(pos.sum()), rho=stats.spearmanr(g.ravel(), d.ravel())[0],
                within=stats.spearmanr(gc.ravel(), dc.ravel())[0], top_agree=float((top == d.argmax(1)).mean())), top, ii

# ======================= VinDr-CXR =======================
V = CX / "trace_moe_vindr"; seeds = [int(x) for x in os.environ.get("MERGE_SEEDS", "42,7,123").split(",")]
if V.exists():
    info = json.load(open(V / "data_info.json")); labels = info["labels"]
    R = {}
    for s in seeds:
        for m, (tag, kind) in {"TRACE-MoE": ("vindr_pair", "trace"), "baseline": ("vindr_pair", "baseline"), "w/o CF": ("vindr_nocf", "trace")}.items():
            d = V / f"{tag}_seed{s}" / kind
            if (d / "test_predictions.npz").exists():
                R[(m, s)] = (dict(np.load(d / "test_predictions.npz", allow_pickle=True)), json.load(open(d / "summary.json")), d)
    Y = R[("TRACE-MoE", 42)][0]["Y"]; N = len(Y)
    W = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(B)]).astype(np.float32)
    models = [m for m in ["TRACE-MoE", "w/o CF", "baseline"] if all((m, s) in R for s in seeds)]
    A = {m: np.array([np.nanmean([auc(Y[:, c], R[(m, s)][0]["p"][:, c]) for c in range(Y.shape[1])]) for s in seeds]) for m in models}
    BA = {m: np.mean([boot_macro_auc(Y, R[(m, s)][0]["p"], W) for s in seeds], 0) for m in models}
    rows = []
    for m in models:
        sm = [R[(m, s)][1] for s in seeds]
        f1 = np.array([np.mean([2 * ((R[(m, s)][0]["p"][:, c] >= R[(m, s)][0]["th"][c]) & (Y[:, c] == 1)).sum() /
                                max((R[(m, s)][0]["p"][:, c] >= R[(m, s)][0]["th"][c]).sum() + Y[:, c].sum(), 1) for c in range(Y.shape[1])]) for s in seeds])
        r = dict(model=m, AUROC=A[m].mean(), AUROC_sd=A[m].std(ddof=1), ci_lo=np.percentile(BA[m], 2.5), ci_hi=np.percentile(BA[m], 97.5),
                 F1=f1.mean(), F1_sd=f1.std(ddof=1), ECE=np.mean([x["calibration_scaled"]["ECE"] for x in sm]),
                 AUPRC=np.mean([x["macro_AUPRC"] for x in sm]))
        if m != "TRACE-MoE":
            dd = A["TRACE-MoE"] - A[m]; h = stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd)); bd = BA["TRACE-MoE"] - BA[m]
            r.update(d=dd.mean(), d_seed_lo=dd.mean() - h, d_seed_hi=dd.mean() + h, d_seeds_pos=int((dd > 0).sum()),
                     d_boot_lo=np.percentile(bd, 2.5), d_boot_hi=np.percentile(bd, 97.5), d_boot_p=min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
        rows.append(r)
    T2 = pd.DataFrame(rows); T2.to_csv(OUT / "vindr_discrimination.csv", index=False); print(T2.round(4).T)
    # per-finding AUROC
    pf = pd.DataFrame({"finding": labels, "n_pos": Y.sum(0).astype(int)})
    for m in models:
        pf[m] = np.mean([[auc(Y[:, c], R[(m, s)][0]["p"][:, c]) for c in range(len(labels))] for s in seeds], 0)
    pf.to_csv(OUT / "vindr_per_finding_auroc.csv", index=False); print(pf.round(3))
    # faithfulness and mask controls
    fr = []
    for m in ["TRACE-MoE", "w/o CF"]:
        for s in seeds:
            z = R[(m, s)][0]; pos = z["faith_P"] >= z["th"][None]
            f, top, ii = faith(z["faith_G"], z["faith_D"], pos)
            d = z["faith_D"][pos]
            row = dict(model=m, seed=s, **f, drop_top=d[ii, top].mean(), drop_rand=z["faith_Drand"][pos][ii, top].mean(), drop_sham=z["faith_Dsham"][pos].mean())
            for k in ["Dprior", "Dmatch"]:
                if f"faith_{k}" in z:
                    dk = z[f"faith_{k}"][pos]; row[f"rho_{k}"] = stats.spearmanr(z["faith_G"][pos].ravel(), dk.ravel())[0]; row[f"drop_top_{k}"] = dk[ii, top].mean()
            fr.append(row)
    F = pd.DataFrame(fr); F.to_csv(OUT / "vindr_faithfulness_runs.csv", index=False); print(F.groupby("model").agg(["mean", "std"]).round(3).T)
    # radiologist boxes
    bx = []
    for m in ["TRACE-MoE", "w/o CF"]:
        for s in seeds:
            f = R[(m, s)][2] / "vindr_box_summary.csv"
            if f.exists():
                b = pd.read_csv(f); b["model"], b["seed"] = m, s; bx.append(b)
    if bx:
        BX = pd.concat(bx); BX.to_csv(OUT / "vindr_box_runs.csv", index=False)
        BS = BX.groupby(["model", "label"]).mean(numeric_only=True).drop(columns="seed"); BS.to_csv(OUT / "vindr_box_summary.csv"); print(BS.round(3))
    # conformal coverage per finding with Beta-binomial test
    cv = []
    for s in seeds:
        z, sm, d = R[("TRACE-MoE", s)]
        cp = pd.read_csv(d / "conformal_standard_mondrian_CP.csv") if not (d / "conformal_evidence_adaptive_CP.csv").exists() else pd.read_csv(d / "conformal_evidence_adaptive_CP.csv")
        ncal = (z["Y_cal"] * z["M_cal"]).sum(0).astype(int); nt = (z["Y"] * z["M"]).sum(0).astype(int)
        for c, l in enumerate(cp.label.values):
            n, t = ncal[c], nt[c]; k = int(np.ceil((n + 1) * 0.9)); cov = float(cp.loc[cp.label == l, "coverage_pos(sens_guarantee)"].iloc[0]); x = int(round(cov * t))
            pmf = stats.betabinom.pmf(np.arange(t + 1), t, k, n + 1 - k) if k <= n else None
            p = float(min(1, pmf[pmf <= pmf[x] * (1 + 1e-9)].sum())) if pmf is not None else np.nan
            row = cp[cp.label == l].iloc[0].to_dict(); row.update(seed=s, n_cal_pos=n, n_test_pos=t, p_exch=p); cv.append(row)
    CV = pd.DataFrame(cv); CV.to_csv(OUT / "vindr_conformal_runs.csv", index=False)
    print(CV.groupby("label")[["n_cal_pos", "n_test_pos", "coverage_pos(sens_guarantee)", "predict_rate", "auto_FNR", "p_exch"]].mean().round(3))
    sm = [R[("TRACE-MoE", s)][1] for s in seeds]; key = "standard_mondrian_CP" if "standard_mondrian_CP" in sm[0] else "evidence_adaptive_CP"
    print("VinDr conformal macro", {k: np.mean([x[key][k] for x in sm]) for k in ["macro_coverage_pos", "predict_rate", "review_rate", "abstain_rate", "auto_accuracy"]})

# ======================= IU-CXR perturbation suite, all seeds =======================
X = CX / "trace_moe_iu" / "analysis_xai_seeds"
if X.exists():
    rows = []
    for f in sorted(X.glob("xai_*_seed*.npz")):
        model, seed = f.stem.split("_")[1], int(f.stem.split("seed")[1])
        a = np.load(f, allow_pickle=True); P = sig(a["z0"] / a["T"][None]); pos = P >= a["th"][None]
        expl = {"Gate": a["gate"], "Grad-CAM": a["gc_share"], "Integrated Gradients": a["ig_share"]}
        for en, E in expl.items():
            for dk in [k for k in a.files if k.startswith("D_")]:
                g, d = E[pos], a[dk][pos]; ok = ~np.isnan(g).any(1); g, d = g[ok], d[ok]
                top = g.argmax(1); ii = np.arange(len(g))
                rows.append(dict(model=model, seed=seed, explanation=en, perturbation=dk[2:], n_pairs=len(g), rho=stats.spearmanr(g.ravel(), d.ravel())[0],
                                 top_agree=float((top == d.argmax(1)).mean()), drop_top=float(d[ii, top].mean())))
    XA = pd.DataFrame(rows); XA.to_csv(OUT / "iu_xai_allseeds_runs.csv", index=False)
    S = XA.groupby(["model", "explanation", "perturbation"]).agg(rho=("rho", "mean"), rho_sd=("rho", "std"), top=("top_agree", "mean"),
                                                                  drop_top=("drop_top", "mean"), seeds=("seed", "nunique"), pairs=("n_pairs", "mean")).reset_index()
    S.to_csv(OUT / "iu_xai_allseeds.csv", index=False); print(S.round(3).to_string())

# ======================= CelebA extra seeds: mask controls =======================
mc = []
for d in sorted(glob.glob(str(CB / "trace_moe" / "celeba_*_seed*" / "trace" / "test_predictions.npz"))):
    z = np.load(d, allow_pickle=True)
    if "faith_Dprior" not in z.files: continue
    tag = Path(d).parts[-3]; pos = z["faith_P"] >= z["th"][None]; G = z["faith_G"][pos]
    f, top, ii = faith(z["faith_G"], z["faith_D"], pos)
    row = dict(run=tag, **f)
    for k in ["D", "Drand", "Dprior", "Dmatch"]:
        dk = z[f"faith_{k}"][pos]; row[f"rho_{k}"] = stats.spearmanr(G.ravel(), dk.ravel())[0]; row[f"drop_top_{k}"] = float(dk[ii, top].mean())
    mc.append(row)
if mc:
    MC = pd.DataFrame(mc); MC.to_csv(OUT / "celeba_mask_controls.csv", index=False); print(MC.round(3).to_string())

# ======================= measured cost =======================
cost = []
for f in glob.glob(str(CX / "trace_moe_vindr" / "vindr_*_seed*" / "*_cost.json")) + glob.glob(str(CB / "trace_moe" / "celeba_*_seed*" / "*_cost.json")):
    j = json.load(open(f)); p = Path(f); j.update(dataset="VinDr-CXR" if "vindr" in p.parts[-2] else "CelebA", run=p.parts[-2], kind=("w/o CF " if "nocf" in p.parts[-2] else "w/o R0 " if "norel" in p.parts[-2] else "") + p.stem.replace("_cost", "")); cost.append(j)
for f in glob.glob(str(X / "cost_*.json")):
    j = json.load(open(f)); j.update(dataset="IU-CXR (inference only)", run="xai_seeds", kind=Path(f).stem.replace("cost_", "")); cost.append(j)
if cost:
    CO = pd.DataFrame(cost); CO.to_csv(OUT / "cost_runs.csv", index=False)
    CS = CO.groupby(["dataset", "kind"]).mean(numeric_only=True); CS.to_csv(OUT / "cost_table.csv"); print(CS.round(2).to_string())
