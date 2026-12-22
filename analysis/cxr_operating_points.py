"""IU-CXR per-finding AUPRC, sensitivity, specificity and PPV at two operating points, TRACE-MoE vs ConvNeXt-T
(the five seed-paired runs pair_seed*). Operating points are fixed on the validation split only:
(a) the validation F1-optimal threshold stored with each run (th), and (b) the threshold that gives 90% sensitivity
on the validation split. Test metrics are averaged over seeds (mean and SD). Report-level bootstrap for macro AUPRC difference."""
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
O = Path("outputs/trace_moe"); OUT = Path("results/mlj_revision"); OUT.mkdir(parents=True, exist_ok=True)
labels = json.load(open(O / "data_info.json"))["labels"]; SEEDS = [42, 7, 123, 2024, 31337]

def thr_at_sens(p, y, target=0.90):
    s = np.sort(p[y == 1])[::-1]
    return s[int(np.ceil(target * len(s))) - 1] if len(s) else np.inf

def ops(p, y, t):
    pr = p >= t; tp = (pr & (y == 1)).sum(); fn = (~pr & (y == 1)).sum(); tn = (~pr & (y == 0)).sum(); fp = (pr & (y == 0)).sum()
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1) if tp + fp else np.nan

rows = []; Z = {}
for s in SEEDS:
    for kind in ["baseline", "trace"]:
        z = np.load(O / f"pair_seed{s}" / kind / "test_predictions.npz", allow_pickle=True); Z[(s, kind)] = z
        for c, l in enumerate(labels):
            m = z["M"][:, c] > 0; y, p = z["Y"][m, c], z["p"][m, c]
            mv = z["M_val"][:, c] > 0; t90 = thr_at_sens(z["p_val"][mv, c], z["Y_val"][mv, c])
            se, sp, ppv = ops(p, y, z["th"][c]); se9, sp9, ppv9 = ops(p, y, t90)
            rows.append(dict(seed=s, model=kind, label=l, n_pos=int(y.sum()), prevalence=y.mean(), AUROC=roc_auc_score(y, p),
                             AUPRC=average_precision_score(y, p), sens_F1op=se, spec_F1op=sp, ppv_F1op=ppv,
                             sens_90op=se9, spec_90op=sp9, ppv_90op=ppv9))
D = pd.DataFrame(rows); D.to_csv(OUT / "iu_operating_points_per_seed.csv", index=False)
cols = ["AUROC", "AUPRC", "sens_F1op", "spec_F1op", "ppv_F1op", "sens_90op", "spec_90op", "ppv_90op"]
A = D.groupby(["label", "model"])[cols].agg(["mean", "std"]); A.columns = [f"{a}_{b}" for a, b in A.columns]
A = A.reset_index().merge(D.groupby("label")[["n_pos", "prevalence"]].first().reset_index(), on="label")
A["label"] = pd.Categorical(A.label, labels); A = A.sort_values(["label", "model"]); A.to_csv(OUT / "iu_operating_points.csv", index=False)
M = D.groupby(["seed", "model"])[cols].mean().groupby("model").agg(["mean", "std"]); print(M.round(3).T)
M.to_csv(OUT / "iu_operating_points_macro.csv")
# report-level bootstrap of macro AUPRC difference, pooled over seeds (resample reports, same draw for all seeds)
pid = Z[(42, "trace")]["pid"]; up = np.unique(pid); idx = {u: np.where(pid == u)[0] for u in up}
rng = np.random.RandomState(0); diffs = []
def macro_ap(z, ii):
    v = []
    for c in range(len(labels)):
        m = z["M"][ii, c] > 0; y = z["Y"][ii, c][m]
        if 0 < y.sum() < len(y): v.append(average_precision_score(y, z["p"][ii, c][m]))
    return np.mean(v)
point = np.mean([macro_ap(Z[(s, "trace")], np.arange(len(pid))) - macro_ap(Z[(s, "baseline")], np.arange(len(pid))) for s in SEEDS])
for b in range(1000):
    ii = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
    diffs.append(np.mean([macro_ap(Z[(s, "trace")], ii) - macro_ap(Z[(s, "baseline")], ii) for s in SEEDS]))
diffs = np.array(diffs); res = dict(macro_AUPRC_diff=point, ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5),
                                    p_two_sided=2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
json.dump(res, open(OUT / "iu_auprc_bootstrap.json", "w"), indent=1); print(res)
print(A[["label", "model", "n_pos", "AUPRC_mean", "sens_F1op_mean", "spec_F1op_mean", "sens_90op_mean", "spec_90op_mean"]].round(3).to_string())
