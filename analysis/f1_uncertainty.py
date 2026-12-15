"""Macro-F1 uncertainty on IU-CXR: seed SD, seed-paired t-interval and report-level cluster bootstrap of the
TRACE-MoE minus comparator difference (thresholds fixed at each run's validation-selected values)."""
import sys, numpy as np, pandas as pd
from scipy import stats
ROOT, OUT = sys.argv[1], sys.argv[2]
SEEDS = [42, 7, 123, 2024, 31337]; B = 2000
MODELS = {"TRACE-MoE": ("pair", "trace"), "ConvNeXt-T baseline": ("pair", "baseline"), "TRACE-MoE w/o CF": ("trace_nocf", "trace"),
          "ViT-S/16": ("vit", "baseline"), "DenseNet-121": ("densenet", "baseline"), "Plain MoE": ("plain_moe", "plain_moe")}
runs = {m: [np.load(f"{ROOT}/{t}_seed{s}/{k}/test_predictions.npz", allow_pickle=True) for s in SEEDS] for m, (t, k) in MODELS.items()}
pid = runs["TRACE-MoE"][0]["pid"].astype(str); up, inv = np.unique(pid, return_inverse=True)
def counts(z):  # per image, per finding: tp, fp, fn (masked)
    pred = z["p"] >= z["th"]; y = z["Y"] > 0.5; m = z["M"] > 0
    return np.stack([(pred & y & m), (pred & ~y & m), (~pred & y & m)]).astype(float)  # 3 x N x C
C = {m: [counts(z) for z in rs] for m, rs in runs.items()}
def macro_f1(c, w):  # w: weight per image (bootstrap multiplicity)
    tp, fp, fn = (c * w[None, :, None]).sum(1)
    return np.mean(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0))
one = np.ones(len(pid))
seedf1 = {m: np.array([macro_f1(c, one) for c in cs]) for m, cs in C.items()}
rng = np.random.RandomState(0); boot = {m: [] for m in C}
for b in range(B):
    w = np.bincount(rng.randint(0, len(up), len(up)), minlength=len(up))[inv].astype(float)
    for m, cs in C.items(): boot[m].append(np.mean([macro_f1(c, w) for c in cs]))
boot = {m: np.array(v) for m, v in boot.items()}
rows = []
for m in C:
    r = {"model": m, "F1": seedf1[m].mean(), "seed_SD": seedf1[m].std(ddof=1)}
    if m != "TRACE-MoE":
        d = seedf1["TRACE-MoE"] - seedf1[m]; t = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        bd = boot["TRACE-MoE"] - boot[m]
        r.update(diff=d.mean(), seeds_pos=int((d > 0).sum()), seed_t_lo=d.mean() - t, seed_t_hi=d.mean() + t,
                 seed_p=stats.ttest_rel(seedf1["TRACE-MoE"], seedf1[m]).pvalue,
                 boot_lo=np.percentile(bd, 2.5), boot_hi=np.percentile(bd, 97.5), boot_p=min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/iu_macro_f1_ci.csv", index=False); print(df.round(4).to_string())
