"""VinDr-CXR: does the lesion side (radiologist boxes) show in the gate and in the intervention effects?
For unilateral lung-finding units (image, finding) of the faithfulness subset, AUROC of gate(RL)-gate(LL) and of
drop(RL)-drop(LL) for predicting a patient-right lesion. Usage: python analysis/vindr_drop_laterality.py <cxr_rev_root>"""
import os, sys, numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.metrics import roc_auc_score
V = Path(sys.argv[1]) / "trace_moe_vindr"; labels = json.load(open(V / "data_info.json"))["labels"]; rows = []
for tag, m in [("vindr_pair", "TRACE-MoE"), ("vindr_nocf", "w/o CF")]:
    for s in [int(x) for x in os.environ.get("MERGE_SEEDS", "42,7,123").split(",")]:
        d = V / f"{tag}_seed{s}" / "trace"; z = np.load(d / "test_predictions.npz", allow_pickle=True)
        bx = pd.read_csv(d / "vindr_box_rows.csv"); bx = bx[(bx.side != "both") & ~bx.label.isin(["Cardiomegaly", "Aortic enlargement"])]
        fid = {iid: k for k, iid in enumerate(z["image_id"][z["faith_idx"]])}
        u = bx[bx.image_id.isin(fid)].copy(); k = u.image_id.map(fid).values; c = u.label.map({l: i for i, l in enumerate(labels)}).values
        G, D = z["faith_G"][k, c], z["faith_D"][k, c]; y = (u.side == "RL").astype(int).values
        rows.append(dict(model=m, seed=s, n=len(u), gate_side_auc=roc_auc_score(y, G[:, 0] - G[:, 1]), drop_side_auc=roc_auc_score(y, D[:, 0] - D[:, 1])))
R = pd.DataFrame(rows); R.to_csv(os.environ.get("MERGE_OUT", "results/mlj_revision") + "/vindr_drop_laterality.csv", index=False)
print(R.round(3)); print(R.groupby("model").mean(numeric_only=True).round(3))
