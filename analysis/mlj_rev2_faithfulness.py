"""MLJ revision 2: one faithfulness protocol for every model (common_faithfulness.npz written by
src/trace_moe_mlj_cxr_rev2.py) plus the image-level tests on TRACE-MoE outputs.

Common protocol (all models, same test images, same fixed anatomical masks):
  explanation E = Grad-CAM share of each region (every model) or the gate weight (gated models);
  effect D = drop of the label logit when the region is blurred / mean-filled / inpainted / noise-filled.
  Pairs = (image, label, region) with the label predicted positive (p >= validation threshold, temperature-scaled).
  pooled rho  : Spearman rho over all pairs;
  within rho  : rho after centring E and D per (label, region), i.e. the image-specific part (primary measure);
  top agree   : the region with the largest E is the region with the largest D.
Usage: python analysis/mlj_rev2_faithfulness.py <run_root> <out_prefix>
"""
import sys, glob, json
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

root, outp = Path(sys.argv[1]), Path(sys.argv[2]); outp.parent.mkdir(parents=True, exist_ok=True)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))

def measures(E, D, pos):
    lab = np.where(pos)[1]; e, d = E[pos], D[pos]
    if len(e) < 10:
        return {}
    ec, dc = e.copy(), d.copy()
    for c in np.unique(lab):
        k = lab == c; ec[k] -= e[k].mean(0); dc[k] -= d[k].mean(0)
    per = [stats.spearmanr(ec[lab == c].ravel(), dc[lab == c].ravel())[0] for c in np.unique(lab) if (lab == c).sum() >= 20]
    return {"n_pairs": int(len(e)), "rho_pooled": stats.spearmanr(e.ravel(), d.ravel())[0],
            "rho_within": stats.spearmanr(ec.ravel(), dc.ravel())[0],
            "rho_within_median_label": float(np.nanmedian(per)) if per else np.nan,
            "top_agree": float((e.argmax(1) == d.argmax(1)).mean())}

rows = []
for f in sorted(glob.glob(str(root / "*_seed*" / "*" / "common_faithfulness.npz"))):
    run, kind = Path(f).parent.parent.name, Path(f).parent.name
    tag, seed = run.rsplit("_seed", 1)
    z = np.load(f, allow_pickle=True)
    P = sig(z["z0"] / z["T"][None]); pos = (P >= z["th"][None]) & (z["M"] > 0)
    expl = {"gradcam": z["gc_share"]}
    if "gate" in z.files and z["gate"].ndim == 3 and z["gate"].shape[-1] == 4 and kind == "trace":
        expl["gate"] = z["gate"][..., 1:]
    for en, E in expl.items():
        for how in ["blur33", "mean", "inpaint", "noise"]:
            r = measures(E, z[f"D_{how}"], pos)
            if r:
                rows.append({"run": tag, "kind": kind, "seed": int(seed), "explanation": en, "intervention": how, **r})
R = pd.DataFrame(rows); R.to_csv(f"{outp}_common_faithfulness_runs.csv", index=False)
S = R.groupby(["run", "kind", "explanation", "intervention"])[["rho_pooled", "rho_within", "rho_within_median_label", "top_agree", "n_pairs"]].agg(["mean", "std", "count"])
S.columns = ["_".join(c) for c in S.columns]; S = S.reset_index(); S.to_csv(f"{outp}_common_faithfulness.csv", index=False)
print(S[S.intervention == "blur33"].round(3).to_string())

# image-level: lesion removal vs mirrored sham (VinDr gate response)
G = []
for f in sorted(glob.glob(str(root / "*_seed*" / "trace" / "vindr_gate_response.csv"))):
    run = Path(f).parent.parent.name; tag, seed = run.rsplit("_seed", 1); d = pd.read_csv(f)
    if not len(d):
        continue
    dl, ds = d.g_les_0 - d.g_les_rm, d.g_les_0 - d.g_les_sham
    w = stats.wilcoxon(dl, ds) if len(d) > 5 else None
    G.append({"run": tag, "seed": int(seed), "n_units": len(d), "gate_drop_lesion_removed": dl.mean(), "gate_drop_sham": ds.mean(),
              "frac_units_lesion_gt_sham": float((dl > ds).mean()), "wilcoxon_p": w.pvalue if w else np.nan,
              "logit_drop_lesion": (d.z0 - d.z_rm).mean(), "logit_drop_sham": (d.z0 - d.z_sham).mean()})
if G:
    GD = pd.DataFrame(G); GD.to_csv(f"{outp}_gate_response_runs.csv", index=False)
    print(GD.groupby("run").agg(["mean", "std"]).round(4).T.to_string())

# partition vs prior divergence and the existing within-label controls on every TRACE-type run
Q = []
for f in sorted(glob.glob(str(root / "*_seed*" / "trace" / "test_predictions.npz"))):
    run = Path(f).parent.parent.name; tag, seed = run.rsplit("_seed", 1); z = np.load(f, allow_pickle=True)
    r = {"run": tag, "seed": int(seed)}
    for k in ["part_tv_default", "part_tv_train", "part_argmax_agree_default"]:
        if k in z.files:
            r[k] = float(np.mean(z[k]))
    if "faith_G" in z.files:
        pos = z["faith_P"] >= z["th"][None]
        r.update({f"own_{k}": v for k, v in measures(z["faith_G"], z["faith_D"], pos).items()})
        if "faith_Dprior" in z.files:
            r.update({f"priormask_{k}": v for k, v in measures(z["faith_G"], z["faith_Dprior"], pos).items()})
    Q.append(r)
if Q:
    QD = pd.DataFrame(Q); QD.to_csv(f"{outp}_trace_runs_partition_and_faithfulness.csv", index=False)
    print(QD.groupby("run").mean(numeric_only=True).round(3).T.to_string())
