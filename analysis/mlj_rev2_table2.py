"""MLJ revision 2: Table 2 rows (discrimination of every model against TRACE-MoE) with the two sources of uncertainty.

For each model: macro AUROC mean (SD over seeds) and the cluster-bootstrap 95% CI of the seed-averaged macro AUROC
(clusters = `pid` of test_predictions.npz: report for IU-CXR, near-duplicate group for VinDr-CXR); the difference
TRACE-MoE minus model on the seeds both share, with the seed-paired t-interval and the bootstrap interval with a two-sided
bootstrap p-value. Macro AUPRC, F1 and ECE are taken from summary.json.
Usage: python analysis/mlj_rev2_table2.py <spec.json> <out.csv>
  spec.json: {"reference": "TRACE-MoE", "models": {"TRACE-MoE": "<glob of run dirs with test_predictions.npz>", ...}}
  the seed is read from the run directory name (..._seed<k>/<kind>)."""
import sys, json, glob, re
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from scipy.stats import rankdata

spec = json.load(open(sys.argv[1])); B = 1000; rng = np.random.default_rng(0)

def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def boot_macro(Y, P, M, W):
    out = np.zeros(len(W)); C = Y.shape[1]
    for c in range(C):
        k = M[:, c] > 0; o = np.argsort(P[k, c], kind="mergesort"); y = Y[k, c][o] == 1; Wo = W[:, k][:, o]
        Wp, Wn = Wo * y, Wo * ~y; out += (Wp * np.cumsum(Wn, 1)).sum(1) / (Wp.sum(1) * Wn.sum(1))
    return out / C

runs = {}
for name, pat in spec["models"].items():
    for d in sorted(glob.glob(pat)):
        d = Path(d)
        if not (d / "test_predictions.npz").exists(): continue
        seed = int(re.search(r"_seed(\d+)", str(d)).group(1)); z = np.load(d / "test_predictions.npz", allow_pickle=True)
        runs.setdefault(name, {})[seed] = (z, json.load(open(d / "summary.json")))
ref = spec["reference"]; z0 = next(iter(runs[ref].values()))[0]
Y, M = z0["Y"], z0["M"] if "M" in z0.files else np.ones_like(z0["Y"]); pid = z0["pid"]
ids = z0["image_id"]
u, inv = np.unique(pid, return_inverse=True)
Wc = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)]).astype(np.float32)
W = Wc[:, inv]
A, BA = {}, {}
for name, rs in runs.items():
    for s, (z, _) in rs.items():
        assert (z["image_id"] == ids).all(), f"test order differs: {name} {s}"
    A[name] = {s: np.nanmean([auc(Y[M[:, c] > 0, c], z["p"][M[:, c] > 0, c]) for c in range(Y.shape[1])]) for s, (z, _) in rs.items()}
    BA[name] = {s: boot_macro(Y, z["p"], M, W) for s, (z, _) in rs.items()}
rows = []
for name, rs in runs.items():
    a = np.array(list(A[name].values())); ba = np.mean(list(BA[name].values()), 0)
    sm = [x[1] for x in rs.values()]
    r = dict(model=name, n_seeds=len(a), seeds=",".join(map(str, sorted(rs))), AUROC=a.mean(), AUROC_sd=a.std(ddof=1) if len(a) > 1 else np.nan,
             ci_lo=np.percentile(ba, 2.5), ci_hi=np.percentile(ba, 97.5), AUPRC=np.mean([x["macro_AUPRC"] for x in sm]),
             AUPRC_sd=np.std([x["macro_AUPRC"] for x in sm], ddof=1), F1=np.mean([x["macro_F1"] for x in sm]),
             F1_sd=np.std([x["macro_F1"] for x in sm], ddof=1), ECE=np.mean([x["calibration_scaled"]["ECE"] for x in sm]))
    if name != ref:
        sh = sorted(set(A[ref]) & set(rs)); dd = np.array([A[ref][s] - A[name][s] for s in sh])
        h = stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else np.nan
        bd = np.mean([BA[ref][s] for s in sh], 0) - np.mean([BA[name][s] for s in sh], 0)
        r.update(shared_seeds=len(sh), d=dd.mean(), d_seed_lo=dd.mean() - h, d_seed_hi=dd.mean() + h, d_seeds_pos=int((dd > 0).sum()),
                 d_boot_lo=np.percentile(bd, 2.5), d_boot_hi=np.percentile(bd, 97.5), d_boot_p=min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(sys.argv[2], index=False); pd.set_option("display.width", 250); print(T.round(4).to_string())
