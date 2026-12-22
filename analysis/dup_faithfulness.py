"""IU-CXR: faithfulness (Spearman rho) and AUROC difference after removing the test images most similar to a
training/validation/calibration image (deep-feature cosine similarity from analysis_dup), five seeds."""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
O = "outputs/trace_moe"; S = [42, 7, 123, 2024, 31337]
dz = np.load(f"{O}/analysis_dup/dup_scores.npz", allow_pickle=True); sim = pd.Series(dz["deep_max"], index=dz["test_image_id"])
rows = []
for q in [0, 0.05, 0.10, 0.20]:
    for s in S:
        for tag in ["pair", "trace_nocf"]:
            z = np.load(f"{O}/{tag}_seed{s}/trace/test_predictions.npz", allow_pickle=True)
            keep_img = sim.loc[z["image_id"]].values <= (np.quantile(sim.values, 1 - q) if q else np.inf)
            k = keep_img[z["faith_idx"]]
            pos = (z["faith_P"] >= z["th"][None]) & k[:, None]
            rows.append(dict(removed=q, seed=s, model=tag, n_images=int(keep_img.sum()), n_pairs=int(pos.sum()),
                             rho=stats.spearmanr(z["faith_G"][pos].ravel(), z["faith_D"][pos].ravel())[0]))
D = pd.DataFrame(rows); D.to_csv("results/mlj_revision/iu_dup_faithfulness.csv", index=False)
print(D.groupby(["removed", "model"]).agg(n=("n_images", "first"), rho=("rho", "mean"), sd=("rho", "std"), pairs=("n_pairs", "mean")).round(3))
