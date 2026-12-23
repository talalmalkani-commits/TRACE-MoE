"""MLJ revision 2: conformal triage per finding and uncertainty baselines at equal deferral.

For every seed-paired run (TRACE-MoE and the matched ConvNeXt-T) of a data set:
 (1) Mondrian split-conformal sets per finding at alpha in {0.05, 0.10, 0.20}, fitted on the calibration split as in the
     training script (score 1-p for positives, p for negatives; finite-sample quantile ceil((n+1)(1-alpha))/n), with
     calibration positives, test positives, whether the positive threshold is finite, positive-class coverage with an
     exact (Clopper-Pearson) 95% interval, automation rate (singleton sets), and missed-positive rate (test positives that
     receive an automatic negative decision). Conflict abstention (2% budget) is not applied here, so the table isolates the
     conformal step.
 (2) Selective classification at equal deferral: per finding the r% most uncertain test cases are deferred, by
     (a) distance of p to the validation threshold, (b) predictive entropy, (c) aleatoric entropy, (d) epistemic (mutual
     information over the 20 MC-dropout passes), (e) expert conflict (TRACE-MoE only), (f) random. Reported: error rate and
     missed-positive rate on the automated cases, at r = 5, 10, 20%.
Usage: python analysis/mlj_rev2_conformal.py <run_root> <run_prefix> <out_prefix> [seeds]
e.g.   python analysis/mlj_rev2_conformal.py outputs/trace_moe pair results/mlj_rev2/iu
"""
import sys, json, math
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

root, prefix, outp = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
seeds = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else [42, 7, 123, 2024, 31337]
outp.parent.mkdir(parents=True, exist_ok=True)
labels = json.load(open(root / "data_info.json"))["labels"]
Hb = lambda p: -(np.clip(p, 1e-7, 1) * np.log(np.clip(p, 1e-7, 1)) + np.clip(1 - p, 1e-7, 1) * np.log(np.clip(1 - p, 1e-7, 1)))

def q(s, a):
    n = len(s)
    if n == 0:
        return np.inf
    k = math.ceil((n + 1) * (1 - a))
    return np.inf if k > n else np.sort(s)[k - 1]

def cp_int(x, n):
    if n == 0:
        return np.nan, np.nan
    return (0.0 if x == 0 else stats.beta.ppf(0.025, x, n - x + 1)), (1.0 if x == n else stats.beta.ppf(0.975, x + 1, n - x))

rows, srows = [], []
for s in seeds:
    for kind in ["trace", "baseline"]:
        f = root / f"{prefix}_seed{s}" / kind / "test_predictions.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        P, Y, M, Pc, Yc, Mc, th = z["p"], z["Y"], z["M"], z["p_cal"], z["Y_cal"], z["M_cal"], z["th"]
        for a in [0.05, 0.10, 0.20]:
            for c, l in enumerate(labels):
                kc, kt = Mc[:, c] > 0, M[:, c] > 0
                q1 = q(1 - Pc[kc & (Yc[:, c] == 1), c], a); q0 = q(Pc[kc & (Yc[:, c] == 0), c], a)
                y, p = Y[kt, c], P[kt, c]
                in1, in0 = (1 - p) <= q1, p <= q0
                single = in1 ^ in0; auto_neg = single & in0; auto_pos = single & in1
                pos = y == 1; x = int(in1[pos].sum()); n = int(pos.sum()); lo, hi = cp_int(x, n)
                rows.append(dict(seed=s, model=kind, alpha=a, label=l, n_cal_pos=int((Yc[kc, c] == 1).sum()),
                                 n_test_pos=n, n_test=int(kt.sum()), pos_threshold_finite=bool(np.isfinite(q1)),
                                 coverage_pos=x / n if n else np.nan, cov_lo=lo, cov_hi=hi,
                                 coverage_neg=float(in0[~pos].mean()), automation=float(single.mean()),
                                 auto_neg_rate=float(auto_neg.mean()), auto_pos_rate=float(auto_pos.mean()),
                                 missed_pos_rate=float((auto_neg & pos).sum() / max(n, 1)),
                                 auto_ppv=float((auto_pos & pos).sum() / max(auto_pos.sum(), 1)) if auto_pos.sum() else np.nan))
        # equal-deferral comparison
        sc = {"margin": -np.abs(P - th[None]), "entropy": Hb(P), "aleatoric": z["alea"], "epistemic": z["epi"]}
        if kind == "trace":
            sc["conflict"] = z["conf"]
        sc["random"] = np.random.RandomState(s).rand(*P.shape)
        for name, U in sc.items():
            for r in [0.05, 0.10, 0.20]:
                err, miss = [], []
                for c in range(len(labels)):
                    kt = np.where(M[:, c] > 0)[0]; u = U[kt, c] + 1e-12 * np.random.RandomState(c).rand(len(kt))
                    keep = kt[u <= np.quantile(u, 1 - r)]
                    yh = P[keep, c] >= th[c]; yy = Y[keep, c] == 1
                    err.append(float((yh != yy).mean())); miss.append(float((~yh & yy).sum() / max(yy.sum(), 1)))
                srows.append(dict(seed=s, model=kind, score=name, defer=r, sel_error=np.mean(err), sel_missed_pos=np.mean(miss)))

D = pd.DataFrame(rows); D.to_csv(f"{outp}_conformal_per_finding_per_seed.csv", index=False)
A = D.groupby(["model", "alpha", "label"]).agg(n_cal_pos=("n_cal_pos", "mean"), n_test_pos=("n_test_pos", "mean"),
    finite_in_seeds=("pos_threshold_finite", "sum"), n_seeds=("seed", "nunique"), coverage_pos=("coverage_pos", "mean"),
    coverage_pos_sd=("coverage_pos", "std"), cov_lo=("cov_lo", "mean"), cov_hi=("cov_hi", "mean"),
    automation=("automation", "mean"), missed_pos_rate=("missed_pos_rate", "mean"), auto_ppv=("auto_ppv", "mean")).reset_index()
A["label"] = pd.Categorical(A.label, labels); A = A.sort_values(["model", "alpha", "label"])
A.to_csv(f"{outp}_conformal_per_finding.csv", index=False)
mac = D.groupby(["model", "alpha", "seed"])[["coverage_pos", "automation", "missed_pos_rate"]].mean().groupby(["model", "alpha"]).agg(["mean", "std"])
mac.to_csv(f"{outp}_conformal_alpha_grid.csv"); print(mac.round(3))
S = pd.DataFrame(srows); S.to_csv(f"{outp}_equal_deferral_per_seed.csv", index=False)
SA = S.groupby(["model", "score", "defer"])[["sel_error", "sel_missed_pos"]].agg(["mean", "std"]).reset_index()
SA.columns = ["_".join(c).strip("_") for c in SA.columns]; SA.to_csv(f"{outp}_equal_deferral.csv", index=False)
print(SA.round(4).to_string())
