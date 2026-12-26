"""MLJ revision 2: discrimination and cost of every model of a data set, over seeds.

Optimisation variability (between seeds) and test-sample uncertainty (bootstrap within one seed, from summary.json)
are reported separately. Per-finding TRACE-MoE minus ConvNeXt-T differences of the seed-paired runs are tested with
a paired t-test over seeds and Holm-corrected over findings.
Usage: python analysis/mlj_rev2_discrimination.py <run_root> <pair_prefix> <out_prefix>
"""
import sys, glob, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

root, pref, outp = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); outp.parent.mkdir(parents=True, exist_ok=True)
rows, pcs = [], []
for f in sorted(glob.glob(str(root / "*_seed*" / "*" / "summary.json"))):
    run, kind = Path(f).parent.parent.name, Path(f).parent.name
    tag, seed = run.rsplit("_seed", 1); s = json.load(open(f))
    cost = Path(f).parent.parent / f"{kind}_cost.json"; c = json.load(open(cost)) if cost.exists() else {}
    tm = Path(f).parent.parent / "time.json"
    rows.append({"run": tag, "kind": kind, "seed": int(seed), "AUROC": s["macro_AUROC"], "AUROC_lo": s["macro_AUROC_CI"][0],
                 "AUROC_hi": s["macro_AUROC_CI"][1], "AUPRC": s.get("macro_AUPRC"), "F1": s.get("macro_F1"),
                 "ECE": s.get("calibration_scaled", {}).get("ECE"),
                 "gain": s.get("macro_AUROC_gain_vs_baseline"), "gain_lo": (s.get("macro_AUROC_gain_CI") or [np.nan])[0],
                 "gain_hi": (s.get("macro_AUROC_gain_CI") or [np.nan, np.nan])[1],
                 "params_M": c.get("params_M"), "GFLOPs": c.get("GFLOPs_forward_per_image"),
                 "train_s_epoch": c.get("train_sec_per_epoch"), "train_mem_MB": c.get("train_peak_mem_MB"),
                 "lat_ms_b1": c.get("latency_ms_per_image_batch1"), "lat_ms_b64": c.get("latency_ms_per_image_batch64"),
                 "mc20_ms_b1": c.get("pipeline_mc20_ms_batch1"), "mc20_img_s_b64": c.get("pipeline_mc20_images_per_s_batch64"),
                 "minutes": json.load(open(tm))["minutes"] if tm.exists() else np.nan})
    p = pd.read_csv(Path(f).parent / "per_class_metrics.csv"); p["run"], p["kind"], p["seed"] = tag, kind, int(seed); pcs.append(p)
R = pd.DataFrame(rows); R.to_csv(f"{outp}_discrimination_runs.csv", index=False)
num = [c for c in R.columns if c not in ("run", "kind", "seed")]
S = R.groupby(["run", "kind"])[num].agg(["mean", "std"]); S["n_seeds"] = R.groupby(["run", "kind"]).seed.nunique()
S.to_csv(f"{outp}_discrimination_summary.csv")
P = pd.concat(pcs)
a = P[(P.run == pref) & (P.kind == "trace")].set_index(["seed", "label"]).AUROC
b = P[(P.run == pref) & (P.kind == "baseline")].set_index(["seed", "label"]).AUROC
d = (a - b).dropna().unstack("label")
out = []
for lab in d.columns:
    x = d[lab].dropna(); t = stats.ttest_1samp(x, 0) if len(x) > 1 else None
    out.append({"label": lab, "n_seeds": len(x), "diff_mean": x.mean(), "diff_sd": x.std(), "p": t.pvalue if t else np.nan,
                "n_pos_test": int(P[(P.run == pref) & (P.label == lab)].n_pos.iloc[0])})
F = pd.DataFrame(out).sort_values("p"); m = len(F)
F["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * F.p.values))
F.to_csv(f"{outp}_per_finding_pair_diff.csv", index=False)
g = d.mean(1); t = stats.ttest_1samp(g, 0)
print(S[[("AUROC", "mean"), ("AUROC", "std"), ("AUPRC", "mean"), ("F1", "mean"), ("ECE", "mean"), ("n_seeds", "")]].round(4).to_string())
print("seed-paired macro gain", round(g.mean(), 4), "sd", round(g.std(), 4), "n", len(g), "p", round(t.pvalue, 4),
      "t-CI", np.round(stats.t.interval(0.95, len(g) - 1, g.mean(), stats.sem(g)), 4))
print(F.round(4).to_string())
