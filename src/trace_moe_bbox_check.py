import os, re, gc, json, math, time, random, glob, warnings
from pathlib import Path
from functools import partial
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

cv2.setNumThreads(0)

class CFG:
    DATASET = "iu"
    IU_ROOT = "auto"
    MIMIC_ROOT = "/kaggle/input/datasets/wasifnafee/mimic-cxr"
    MIMIC_PATIENTS_CSV = None
    NIH_ROOT = "auto"
    EXTERNAL = "nih"
    EXTERNAL_ROOT = "/kaggle/input"
    EXTERNAL_CSV = "valid.csv"
    EXTERNAL_MAX = None                  # None = full official NIH test list
    OUT = "/kaggle/working/trace_moe"
    RUN_TAG = "trace"
    IMG_SIZE = 256
    USE_CACHE = True
    CACHE_DIR = "/tmp/trace_cache"
    FRACTION = 1.0
    MAX_TRAIN_IMAGES = 120_000
    MAX_EVAL_IMAGES = 20_000
    TEST_FRAC_IF_NO_SPLIT = 0.15
    VAL_FRAC, CAL_FRAC, SPLIT_SEED = 0.10, 0.10, 2026
    BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
    PRETRAINED = True
    D = 256
    ABLATE = []   # any of: no_anat, no_stab, no_rel, no_asym, no_meta, no_cf, single_expert, uniform_gate
    EPOCHS, BATCH, NUM_WORKERS = 10, 48, 4
    LR_BACKBONE, LR_HEAD, WD = 1e-4, 5e-4, 0.05
    WARMUP_EPOCHS, PATIENCE = 1, 3
    AMP = True
    SEEDS = [42]
    RUN_BASELINE = True
    BASELINE_NPZ = None
    W_EXP, W_STAB, W_SH, W_CF, W_INV, W_PRIOR, W_PART = 0.3, 0.5, 0.5, 0.3, 0.5, 0.05, 0.01
    STAB_TAU, CF_MARGIN, CF_INV_TAU, CF_START_EPOCH, META_DROP = 0.1, 1.0, 0.10, 1, 0.3
    MC_SAMPLES = 20
    ALPHA = 0.10
    ABSTAIN_BUDGET = 0.02
    LAMBDA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
    N_BOOT = 1000
    N_FAITH = 3000

if CFG.DATASET == "iu":  # ~3.8k frontal images: longer training, larger calibration/test shares
    CFG.EPOCHS, CFG.PATIENCE, CFG.BATCH, CFG.WARMUP_EPOCHS = 40, 8, 32, 2
    CFG.VAL_FRAC, CFG.CAL_FRAC, CFG.TEST_FRAC_IF_NO_SPLIT = 0.10, 0.15, 0.20
    CFG.N_FAITH, CFG.LR_BACKBONE = 1000, 5e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

USE_AMP = CFG.AMP and DEVICE.type == "cuda"

EXPERTS = ["G", "RL", "LL", "CM"]

PARTS = ["RL", "LL", "CM", "BG"]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True

_PRIOR_GROUPS = {
    "cardiomediastinal": ((0.20, 0.05, 0.05, 0.70), ["Cardiomegaly", "Enlarged Cardiomediastinum", "Hernia"]),
    "pleural_lateral":   ((0.20, 0.35, 0.35, 0.10), ["Effusion", "Pleural Effusion", "Pneumothorax",
                                                     "Pleural_Thickening", "Pleural Other"]),
    "focal_parenchymal": ((0.25, 0.32, 0.32, 0.11), ["Nodule", "Mass", "Lung Lesion", "Calcified Granuloma", "Atelectasis", "Consolidation",
                                                     "Pneumonia", "Infiltration", "Lung Opacity"]),
    "diffuse":           ((0.40, 0.25, 0.25, 0.10), ["Edema", "Emphysema", "Fibrosis"]),
    "global":            ((0.70, 0.10, 0.10, 0.10), ["Fracture", "Support Devices"]),
}

def relevance_prior(labels):
    R = np.full((len(labels), 4), 0.25, np.float32)
    for w, names in _PRIOR_GROUPS.values():
        for i, l in enumerate(labels):
            if l in names:
                R[i] = w
    return torch.tensor(R / R.sum(1, keepdims=True))

def list_inputs(base="/kaggle/input", depth=5, limit=60):
    out = []
    for d, dirs, files in os.walk(base, followlinks=True):
        lvl = d[len(base):].count(os.sep)
        out.append("  " * lvl + os.path.basename(d) + f"/  ({len(files)} files: {files[:4]})")
        dirs[:] = sorted(dirs)[:8] if lvl < depth - 1 else []
        if len(out) >= limit:
            break
    return "\n".join(out)

def find_root(default, marker, base=os.environ.get("KAGGLE_INPUT", "/kaggle/input")):
    if default and default != "auto" and Path(default, marker).exists():
        return default
    for d, dirs, files in os.walk(base, followlinks=True):
        if any(f.lower() == marker.lower() for f in files):
            return d
        lvl = d[len(base):].count(os.sep)
        dirs[:] = [x for x in dirs if not x.lower().startswith("images")] if lvl < 6 else []
    raise FileNotFoundError(f"'{marker}' not found under {base}. Current inputs:\n{list_inputs(base)}")

def load_resize(path, S):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img is not None and img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img is None:
        raise IOError(path)
    return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)

_PRIOR_CACHE = {}

def anatomical_log_prior(h, w, device):
    key = (h, w, str(device))
    if key not in _PRIOR_CACHE:
        v = torch.linspace(0, 1, h, device=device)[:, None]
        u = torch.linspace(0, 1, w, device=device)[None, :]
        g = lambda cu, cv, su, sv: torch.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))
        P = torch.stack([g(0.30, 0.45, 0.12, 0.22), g(0.70, 0.45, 0.12, 0.22), g(0.52, 0.58, 0.09, 0.24),
                         torch.full((h, w), 0.15, device=device)]) + 1e-4
        _PRIOR_CACHE[key] = (P / P.sum(0, keepdim=True)).log()
    return _PRIOR_CACHE[key]

class GeM(nn.Module):
    def __init__(self, p=3.0):
        super().__init__(); self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return x.clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1.0 / self.p)

class Expert(nn.Module):
    def __init__(self, i, C, h=512, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(i), nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, C))

    def forward(self, x):
        return self.net(x)

class _Base(nn.Module):
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _backbone(self, cfg):
        self.backbone = timm.create_model(cfg.BACKBONE, pretrained=cfg.PRETRAINED, num_classes=0, global_pool="")
        self.nf = self.backbone.num_features

    def features(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.MEAN.to(x)) / self.STD.to(x)
        Fm = self.backbone.forward_features(x)
        if Fm.ndim == 4 and Fm.shape[1] != self.nf and Fm.shape[-1] == self.nf:
            Fm = Fm.permute(0, 3, 1, 2)
        return Fm

    def set_mc(self, on):
        for m in self.mc_dropouts:
            m.train(on)

    def forward(self, x, meta, meta_keep=None):
        f, logP = self.encode(x)
        o = self.heads(f, meta, meta_keep)
        o["logP"] = logP
        return o

class BaselineNet(_Base):
    def __init__(self, cfg, C, *a, **k):
        super().__init__(); self._backbone(cfg)
        self.pool = GeM()
        self.head = nn.Sequential(nn.LayerNorm(self.nf), nn.Dropout(0.3), nn.Linear(self.nf, C))
        self.mc_dropouts = [m for m in self.head.modules() if isinstance(m, nn.Dropout)]

    def encode(self, x):
        return self.pool(self.features(x)), None

    def heads(self, f, meta, meta_keep=None):
        return {"logits": self.head(f)}

class TRACEMoE(_Base):
    def __init__(self, cfg, C, R0, meta_dim=5):
        super().__init__(); self._backbone(cfg)
        self.ab, self.C, d, nf = set(cfg.ABLATE), C, cfg.D, self.nf
        self.meta_drop = cfg.META_DROP
        self.part_head = nn.Sequential(nn.Conv2d(nf, 128, 1), nn.GELU(), nn.Conv2d(128, 4, 1))
        nn.init.zeros_(self.part_head[-1].weight); nn.init.zeros_(self.part_head[-1].bias)
        self.gem = GeM()
        mk = lambda: nn.Sequential(nn.LayerNorm(nf), nn.Linear(nf, d))
        self.proj_g, self.proj_lung, self.proj_c = mk(), mk(), mk()
        self.side = nn.Parameter(torch.zeros(2, d))
        self.asym = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.exp_g, self.exp_lung, self.exp_c = Expert(d, C), Expert(2 * d, C), Expert(d, C)
        self.stab_head = nn.Sequential(nn.Linear(d + 4, 64), nn.GELU(), nn.Linear(64, 1))
        self.meta_enc = nn.Sequential(nn.Linear(meta_dim, 32), nn.GELU())
        self.meta_null = nn.Parameter(torch.zeros(32))
        self.gate_red = nn.Linear(d, 64)
        self.gate_mlp = nn.Sequential(nn.Linear(4 * 64 + 4 + 32, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, C * 4))
        nn.init.zeros_(self.gate_mlp[-1].weight); nn.init.zeros_(self.gate_mlp[-1].bias)
        self.register_buffer("R0", R0.clone())
        self.R_logit = nn.Parameter(R0.clamp_min(1e-4).log().clone())
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.mc_dropouts = [m for mod in [self.exp_g, self.exp_lung, self.exp_c, self.gate_mlp]
                            for m in mod.modules() if isinstance(m, nn.Dropout)]

    def encode(self, x):
        Fm = self.features(x)
        lp = anatomical_log_prior(Fm.shape[2], Fm.shape[3], Fm.device).to(Fm.dtype)
        logits = lp.unsqueeze(0).expand(Fm.size(0), -1, -1, -1)
        if "no_anat" not in self.ab:
            logits = logits + self.part_head(Fm)
        logP = F.log_softmax(logits.float(), 1)
        w = logP.exp()[:, :3].to(Fm.dtype)
        pooled = torch.einsum("bchw,brhw->brc", Fm, w) / (w.sum((2, 3))[..., None] + 1e-6)
        f = torch.stack([self.proj_g(self.gem(Fm.float()).to(Fm.dtype)),
                         self.proj_lung(pooled[:, 0]) + self.side[0],
                         self.proj_lung(pooled[:, 1]) + self.side[1],
                         self.proj_c(pooled[:, 2])], 1)
        return f, logP

    def heads(self, f, meta, meta_keep=None):
        B, K = f.size(0), 4
        fg, frl, fll, fc = f.unbind(1)
        a = self.asym(torch.cat([(frl - fll).abs(), frl * fll], -1))
        if "no_asym" in self.ab:
            a = torch.zeros_like(a)
        Z = torch.stack([self.exp_g(fg), self.exp_lung(torch.cat([frl, a], -1)),
                         self.exp_lung(torch.cat([fll, a], -1)), self.exp_c(fc)], 1)
        eye = torch.eye(K, device=f.device, dtype=f.dtype).expand(B, -1, -1)
        s_hat = torch.sigmoid(self.stab_head(torch.cat([f.detach(), eye], -1)).squeeze(-1)).float()
        m = self.meta_enc(meta.to(f.dtype))
        if meta_keep is None:
            meta_keep = (torch.rand(B, 1, device=f.device) > self.meta_drop) if self.training else \
                torch.ones(B, 1, dtype=torch.bool, device=f.device)
        if "no_meta" in self.ab:
            meta_keep = torch.zeros_like(meta_keep)
        m = torch.where(meta_keep, m, self.meta_null.to(m.dtype).expand_as(m))
        gi = torch.cat([self.gate_red(f).flatten(1), s_hat.detach().to(f.dtype), m], -1)
        gl = self.gate_mlp(gi).view(B, self.C, K).float()
        if "no_rel" not in self.ab:
            gl = gl + F.log_softmax(self.R_logit, -1)[None]
        if "no_stab" not in self.ab:
            gl = gl + F.softplus(self.beta) * torch.log(s_hat.detach() + 1e-4)[:, None, :]
        g = F.softmax(gl, -1)
        for _k, _n in enumerate(EXPERTS):
            if f"drop_{_n}" in self.ab:
                _m = torch.ones(K, device=g.device); _m[_k] = 0
                g = g * _m; g = g / g.sum(-1, keepdim=True).clamp_min(1e-8)
        if "single_expert" in self.ab:
            g = torch.zeros_like(g); g[..., 0] = 1
        elif "uniform_gate" in self.ab:
            g = torch.full_like(g, 1.0 / K)
        z = (g * Z.float().transpose(1, 2)).sum(-1)
        return {"logits": z, "expert_logits": Z.float(), "gate": g, "s_hat": s_hat, "f": f, "meta_keep": meta_keep}
import subprocess, sys, shutil
print("device:", DEVICE)

# ======================= A1: gate vs radiologist boxes (NIH BBox_List_2017) =======================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
IN = None
for d, dirs, files in os.walk(os.environ.get("KAGGLE_INPUT", "/kaggle/input"), followlinks=True):
    if "data_info.json" in files and "trace_moe" in d:
        IN = Path(d); break
print("prev outputs:", IN)
info = json.load(open(IN / "data_info.json")); labels = info["labels"]; C = len(labels)
R0 = relevance_prior(labels)
OUTB = Path(os.environ.get("OUTB", "/kaggle/working/bbox")); OUTB.mkdir(parents=True, exist_ok=True)
nih_root = Path(find_root("auto", "Data_Entry_2017.csv"))
bbf = find_root("auto", "BBox_List_2017.csv")
bb = pd.read_csv(Path(bbf) / "BBox_List_2017.csv")
bb = bb.iloc[:, :6]; bb.columns = ["image_id", "finding", "x", "y", "w", "h"]
print("bboxes", len(bb), bb.finding.value_counts().to_dict())
de = pd.read_csv(nih_root / "Data_Entry_2017.csv")
de = de.rename(columns={"Image Index": "image_id"})
paths = {os.path.basename(p): p for p in glob.glob(str(nih_root / "images*" / "images" / "*.png")) + glob.glob(str(nih_root / "images" / "*.png"))}
MAP = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Effusion": "Pleural Effusion",
       "Nodule": "Nodule", "Infiltrate": "Lung Opacity", "Infiltration": "Lung Opacity"}
bb["label"] = bb.finding.map(MAP); bb = bb[bb.label.notna()].copy()
bb = bb.merge(de[["image_id", "OriginalImage[Width", "Height]", "Patient Age", "Patient Gender", "View Position", "Finding Labels"]], on="image_id")
bb["path"] = bb.image_id.map(paths); bb = bb[bb.path.notna()].reset_index(drop=True)
print("usable boxes", len(bb), bb.label.value_counts().to_dict())
imgs = bb.drop_duplicates("image_id").reset_index(drop=True)
S = CFG.IMG_SIZE
X, WH = [], []
for p in imgs.path:
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE); WH.append(im.shape[::-1]); X.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA))
X = np.stack(X); WH = np.array(WH, float)
print("png sizes", np.unique(WH, axis=0)[:5])
meta = np.concatenate([(imgs["Patient Age"].clip(0, 100) / 100.0).values[:, None],
                       np.stack([(imgs["Patient Gender"] == "M"), (imgs["Patient Gender"] == "F")], 1),
                       np.stack([(imgs["View Position"] == "PA"), (imgs["View Position"] == "AP")], 1)], 1).astype(np.float32)
CFG.PRETRAINED = False

def run_model(ck, kind="trace"):
    m = (TRACEMoE(CFG, C, R0) if kind == "trace" else BaselineNet(CFG, C)).to(DEVICE)
    m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
    out = {"P": [], "g": [], "z": []}
    with torch.no_grad():
        for i in range(0, len(X), 32):
            x = torch.from_numpy(X[i:i + 32]).float().div(255)[:, None].to(DEVICE)
            mt = torch.from_numpy(meta[i:i + 32]).to(DEVICE)
            with torch.autocast("cuda", enabled=USE_AMP):
                o = m(x, mt)
            if kind == "trace":
                P = F.interpolate(o["logP"].exp().float(), size=(S, S), mode="bilinear", align_corners=False)
                out["P"].append(P.cpu().numpy().astype(np.float16)); out["g"].append(o["gate"].float().cpu().numpy())
            out["z"].append(o["logits"].float().cpu().numpy())
    del m; torch.cuda.empty_cache()
    return {k: np.concatenate(v) for k, v in out.items() if v}

res = {}
for name, ck in [("trace", IN / "pair_seed42" / "trace_best.pt"), ("nocf", IN / "trace_nocf_seed42" / "trace_best.pt")]:
    print(name, ck.exists()); res[name] = run_model(ck)
np.savez_compressed(OUTB / "bbox_outputs.npz", image_id=imgs.image_id.values, **{f"{n}_{k}": v for n, r in res.items() for k, v in r.items()})
iid = {v: i for i, v in enumerate(imgs.image_id)}
REG = ["RL", "LL", "CM"]
rows = []
for _, b in bb.iterrows():
    i = iid[b.image_id]; c = labels.index(b.label)
    sx, sy = S / WH[i, 0], S / WH[i, 1]
    x0, y0 = int(np.floor(b.x * sx)), int(np.floor(b.y * sy))
    x1, y1 = int(np.ceil((b.x + b.w) * sx)), int(np.ceil((b.y + b.h) * sy))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(S, max(x1, x0 + 1)), min(S, max(y1, y0 + 1))
    box = np.zeros((S, S), bool); box[y0:y1, x0:x1] = True
    cx = (x0 + x1) / 2 / S
    r = {"image_id": b.image_id, "label": b.label, "box_area_frac": box.mean(), "box_cx": cx,
         "box_side": "RL" if cx < 0.5 else "LL"}
    for n, o in res.items():
        P = o["P"][i].astype(np.float32); g = o["g"][i, c]   # g over G,RL,LL,CM
        inbox = [P[k][box].mean() for k in range(3)]
        r[f"{n}_box_region"] = REG[int(np.argmax(inbox))]
        r[f"{n}_top_region"] = REG[int(np.argmax(g[1:]))]
        r[f"{n}_gRL"], r[f"{n}_gLL"], r[f"{n}_gCM"], r[f"{n}_gG"] = g[1], g[2], g[3], g[0]
        Mc = sum(g[k + 1] * P[k] for k in range(3))
        r[f"{n}_enrich"] = (Mc[box].sum() / Mc.sum()) / box.mean()
        yy, xx = np.unravel_index(np.argmax(Mc), Mc.shape)
        pad = 8; r[f"{n}_point_hit"] = bool(box[max(0, yy - pad):yy + pad + 1, max(0, xx - pad):xx + pad + 1].any())
        r[f"{n}_prob"] = float(1 / (1 + np.exp(-o["z"][i, c])))
    r["prior_top_region"] = REG[int(np.argmax(R0[c, 1:].numpy()))]
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(OUTB / "bbox_rows.csv", index=False)
summ = []
for lab, g in list(D.groupby("label")) + [("ALL", D)]:
    s = {"label": lab, "n": len(g)}
    for n in res:
        s[f"{n}_top_eq_box"] = (g[f"{n}_top_region"] == g[f"{n}_box_region"]).mean()
        lung = g[g.label != "Cardiomegaly"]
        s[f"{n}_laterality"] = ((lung[f"{n}_gRL"] > lung[f"{n}_gLL"]) == (lung.box_side == "RL")).mean() if len(lung) else np.nan
        s[f"{n}_enrich_median"] = g[f"{n}_enrich"].median(); s[f"{n}_point"] = g[f"{n}_point_hit"].mean()
        if len(lung) and lung.box_side.nunique() > 1:
            s[f"{n}_side_auc"] = roc_auc_score((lung.box_side == "RL").astype(int), lung[f"{n}_gRL"] - lung[f"{n}_gLL"])
    s["box_RL_share"] = (g.box_side == "RL").mean()
    summ.append(s)
SM = pd.DataFrame(summ); SM.to_csv(OUTB / "bbox_summary.csv", index=False); print(SM.round(3).to_string())

# qualitative figure: 2 random boxes per finding (seeded, not cherry-picked)
rng = np.random.RandomState(0); COLS = {"RL": "#257de0", "LL": "#00b894", "CM": "#f47230"}
pick = []
for lab in ["Cardiomegaly", "Pleural Effusion", "Atelectasis", "Nodule"]:
    g = D[D.label == lab]; pick += list(g.sample(min(2, len(g)), random_state=rng).index)
fig, axs = plt.subplots(2, 4, figsize=(12, 6.6))
for ax, j in zip(axs.T.ravel(), pick):
    r = D.loc[j]; i = iid[r.image_id]; b = bb.loc[j]
    sx, sy = S / WH[i, 0], S / WH[i, 1]
    ax.imshow(X[i], cmap="gray"); P = res["trace"]["P"][i].astype(np.float32)
    lab_map = np.argmax(P, 0)
    for k, nm in enumerate(REG):
        ax.contour((lab_map == k).astype(float), levels=[0.5], colors=[COLS[nm]], linewidths=1.6)
    ax.add_patch(Rectangle((b.x * sx, b.y * sy), b.w * sx, b.h * sy, fill=False, ec="#ffd400", lw=2, ls="--"))
    ax.set_title(f"{r.label}\ngate G {r.trace_gG:.2f} | RL {r.trace_gRL:.2f} | LL {r.trace_gLL:.2f} | CM {r.trace_gCM:.2f}", fontsize=8)
    ax.axis("off")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=COLS["RL"]), Line2D([], [], color=COLS["LL"]), Line2D([], [], color=COLS["CM"]), Line2D([], [], color="#ffd400", ls="--")],
           ["Patient-right lung partition", "Patient-left lung partition", "Cardio-mediastinal partition", "Radiologist box (NIH)"], loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUTB / "fig_bbox_examples.png", dpi=200); plt.close(fig)
print("DONE")
