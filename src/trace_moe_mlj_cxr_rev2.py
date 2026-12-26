# TRACE-MoE, Machine Learning journal revision 2 (chest radiographs). Based on src/trace_moe_mlj_cxr_rev.py; model,
# losses and evaluation of TRACE-MoE unchanged. Adds:
#  (1) VinDr-CXR split by groups of possibly related images (perceptual hash + deep-feature near-duplicates, checked
#      against the DICOM sex/age tags), 5 seeds of TRACE-MoE, matched ConvNeXt-T and w/o CF;
#  (2) competing explanation-faithfulness methods on the same split and budget: input-gradient regularisation (RRR),
#      gate supervision towards the prior, sparse-routing regularisation, plain MoE, DenseNet-121, ViT-S/16;
#  (3) a common faithfulness protocol for every model (Grad-CAM region share and gate vs intervention effect on the
#      fixed anatomical masks; blur, mean, Telea inpainting and noise interventions);
#  (4) incorrect / random / uniform / shifted priors and a fixed partition (IU-CXR), partition-vs-prior divergence;
#  (5) lesion-removal test of gate response with mirrored-box sham (VinDr boxes);
#  (6) IU-CXR models tested on VinDr-CXR (both radiologist-assigned labels) as an external set;
#  (7) FLOPs and latency of the deployed pipeline including the 20 Monte Carlo dropout passes of the heads.
# Based on src/trace_moe_revision3.py (unchanged model, losses and evaluation). Adds:
#  (1) VinDr-CXR as a second clinical training/test set (labels: finding marked by at least 2 of 3 radiologists;
#      radiologist boxes used for region and laterality tests), 3 seeds, TRACE-MoE + matched baseline + w/o CF;
#  (2) on IU-CXR, the alternative-perturbation, Grad-CAM/IG and control analyses repeated on all five retrained seeds
#      (revision-3 checkpoints), with two new controls: the fixed spatial prior as mask and a matched donor partition;
#  (3) measured training time, inference latency and GPU memory.
# TRACE-MoE: Trustworthy Region-Arbitrated Counterfactual-Evidence Mixture-of-Experts
# Revision-3 run (based on revision-2): retrains TRACE-MoE and TRACE-MoE w/o CF (5 seeds each, checkpoints kept) and evaluates
# NIH twice: with recorded metadata and with the metadata input set to the learned null token; adds IU near-duplicate analysis.
# Revision-2 run: fixes backbone carry-over between jobs (cfg.BACKBONE now set per job), reruns affected jobs,
# adds ViT-S baseline, 5-seed DenseNet/Plain-MoE, and analyses (xai, bbox_asym, unc) on the seed-42 checkpoints.
# Original pipeline (Talal's notebook) + multi-seed / baseline runner added for the AIIM revision.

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
    DATASET = os.environ.get("TRACE_DATASET", "iu")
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
    RRR_LAMBDA = 1.0          # weight of the normalised outside-region input-gradient energy (RRR comparator)
    W_GATESUP = 1.0           # gate supervision towards R0 (region-supervised routing comparator)
    W_ROUTE_ENT = 0.1         # per-image gate entropy penalty (sparse-routing comparator)
    SPATIAL = "default"       # spatial prior variant: default | shift | uniform
    PRIOR_VARIANT = "default" # label-region prior variant: default | random | uniform
    GROUP_DUPS = True         # VinDr: group near-duplicate images before splitting

if CFG.DATASET == "iu":  # ~3.8k frontal images: longer training, larger calibration/test shares
    CFG.EPOCHS, CFG.PATIENCE, CFG.BATCH, CFG.WARMUP_EPOCHS = 40, 8, 32, 2
    CFG.VAL_FRAC, CFG.CAL_FRAC, CFG.TEST_FRAC_IF_NO_SPLIT = 0.10, 0.15, 0.20
    CFG.N_FAITH, CFG.LR_BACKBONE = 1000, 5e-5

if CFG.DATASET == "vindr":  # 15,000 radiographs, 3 radiologists each
    CFG.EPOCHS, CFG.PATIENCE, CFG.BATCH, CFG.WARMUP_EPOCHS = 15, 4, 32, 1
    CFG.VAL_FRAC, CFG.CAL_FRAC, CFG.TEST_FRAC_IF_NO_SPLIT = 0.10, 0.15, 0.20
    CFG.N_FAITH, CFG.EXTERNAL = 1500, None

if CFG.DATASET == "iu":
    CFG.EXTERNAL = os.environ.get("TRACE_EXTERNAL", "nih")
SMOKE = os.environ.get("SMOKE") == "1"   # local CPU test only: tiny data, no pretrained weights
if SMOKE:
    CFG.EPOCHS, CFG.N_BOOT, CFG.MC_SAMPLES, CFG.N_FAITH, CFG.PRETRAINED, CFG.BATCH, CFG.NUM_WORKERS, CFG.IMG_SIZE = 2, 20, 3, 40, False, 8, 0, 64
    CFG.CF_START_EPOCH, CFG.LAMBDA_GRID = 0, [0.0, 1.0]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = CFG.AMP and DEVICE.type == "cuda"
EXPERTS = ["G", "RL", "LL", "CM"]
PARTS = ["RL", "LL", "CM", "BG"]
print("device:", DEVICE, "| amp:", USE_AMP, "| torch", torch.__version__, "| timm", timm.__version__)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True

NIH_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
              "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
CHEX_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
               "Lung Lesion", "Lung Opacity", "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax",
               "Support Devices"]

_PRIOR_GROUPS = {
    "cardiomediastinal": ((0.20, 0.05, 0.05, 0.70), ["Cardiomegaly", "Enlarged Cardiomediastinum", "Hernia", "Aortic enlargement"]),
    "pleural_lateral":   ((0.20, 0.35, 0.35, 0.10), ["Effusion", "Pleural Effusion", "Pneumothorax",
                                                     "Pleural_Thickening", "Pleural Other", "Pleural effusion", "Pleural thickening"]),
    "focal_parenchymal": ((0.25, 0.32, 0.32, 0.11), ["Nodule", "Mass", "Lung Lesion", "Calcified Granuloma", "Atelectasis", "Consolidation",
                                                     "Pneumonia", "Infiltration", "Lung Opacity", "Nodule/Mass", "Calcification", "Other lesion"]),
    "diffuse":           ((0.40, 0.25, 0.25, 0.10), ["Edema", "Emphysema", "Fibrosis", "ILD", "Pulmonary fibrosis"]),
    "global":            ((0.70, 0.10, 0.10, 0.10), ["Fracture", "Support Devices"]),
}

def relevance_prior(labels, variant=None):
    variant = CFG.PRIOR_VARIANT if variant is None else variant
    R = np.full((len(labels), 4), 0.25, np.float32)
    for w, names in _PRIOR_GROUPS.values():
        for i, l in enumerate(labels):
            if l in names:
                R[i] = w
    if variant == "random":      # incorrect label-region prior: rows drawn from Dirichlet(1), fixed seed
        R = np.random.RandomState(0).dirichlet(np.ones(4), len(labels)).astype(np.float32)
    elif variant == "uniform":
        R = np.full((len(labels), 4), 0.25, np.float32)
    return torch.tensor(R / R.sum(1, keepdims=True))

def build_nih(root):
    root = Path(root)
    df = pd.read_csv(root / "Data_Entry_2017.csv")
    paths = {os.path.basename(p): p for p in glob.glob(str(root / "images*" / "images" / "*.png"))
             + glob.glob(str(root / "images" / "*.png"))}
    df["path"] = df["Image Index"].map(paths)
    miss = df.path.isna().sum()
    if miss:
        print(f"warning: {miss} images listed but not found; dropped")
    df = df[df.path.notna()].copy()
    fl = df["Finding Labels"].str.split("|")
    for c in NIH_LABELS:
        df[c] = fl.apply(lambda s: float(c in s))
    test = set(open(root / "test_list.txt").read().split())
    df = pd.DataFrame({
        "image_id": df["Image Index"], "path": df["path"], "pid": df["Patient ID"].astype(str),
        "age": df["Patient Age"].clip(0, 100) / 100.0, "sex": df["Patient Gender"].map({"M": "M", "F": "F"}),
        "view": df["View Position"], "orig_w": df["OriginalImage[Width"], "orig_h": df["Height]"],
        "split": np.where(df["Image Index"].isin(test), "test", "trainval"), **{c: df[c] for c in NIH_LABELS}})
    return df.sort_values("image_id").reset_index(drop=True), NIH_LABELS

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".dcm", ".dicom"}
_SCAN = {}

def scan_dataset(root, verbose=True):
    root = str(root)
    if root in _SCAN:
        return _SCAN[root]
    if not Path(root).exists():
        raise FileNotFoundError(f"{root} not found")
    imgs, csvs, ext = [], [], defaultdict(int)
    for d, _, files in os.walk(root, followlinks=True):
        for f in files:
            e = os.path.splitext(f)[1].lower(); ext[e] += 1
            if e in IMG_EXT:
                imgs.append(os.path.join(d, f))
            elif e in (".csv",) or f.endswith(".csv.gz"):
                csvs.append(os.path.join(d, f))
    if verbose:
        print(f"[scan] {root}\n  file types: {dict(sorted(ext.items(), key=lambda x: -x[1])[:8])}")
    _SCAN[root] = (imgs, sorted(csvs))
    return _SCAN[root]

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

IU_LABELS = ["Atelectasis", "Cardiomegaly", "Pleural Effusion", "Lung Opacity", "Consolidation", "Edema", "Pneumonia",
             "Pneumothorax", "Nodule", "Mass", "Calcified Granuloma", "Emphysema", "Fracture", "Hernia", "Support Devices"]
IU_KEYS = {
    "Atelectasis": r"atelecta", "Cardiomegaly": r"cardiomegaly", "Pleural Effusion": r"pleural effusion",
    "Lung Opacity": r"\bopacity\b|infiltrate|airspace disease", "Consolidation": r"consolidation",
    "Edema": r"edema|pulmonary congestion", "Pneumonia": r"pneumonia", "Pneumothorax": r"pneumothorax",
    "Nodule": r"\bnodule", "Mass": r"^mass\b|\bmass\b", "Calcified Granuloma": r"granulom",
    "Emphysema": r"emphysema", "Fracture": r"fracture", "Hernia": r"hernia",
    "Support Devices": r"catheter|medical device|surgical instrument|\btube|pacemaker|stent|sutures|implant",
}

def iu_codes_to_labels(mesh, problems):
    terms = [t.strip().lower() for t in f"{mesh};{problems}".split(";") if t.strip() and t.strip().lower() != "nan"]
    return {l: float(any(re.search(p, t) for t in terms)) for l, p in IU_KEYS.items()}

def build_iu(root, min_pos=40):
    imgs, csvs = scan_dataset(root)
    reps = [c for c in csvs if {"uid", "MeSH"} <= set(pd.read_csv(c, nrows=1).columns)]
    projs = [c for c in csvs if {"uid", "filename", "projection"} <= set(pd.read_csv(c, nrows=1).columns)]
    if not reps or not projs or not imgs:
        raise RuntimeError(f"Indiana files not recognised under {root}")
    rep, proj = pd.read_csv(reps[0]), pd.read_csv(projs[0])
    by_name = {os.path.basename(p): p for p in imgs}
    n0 = len(proj)
    proj = proj[proj.projection.astype(str).str.lower().str.startswith("frontal")]
    df = proj.merge(rep, on="uid", how="inner")
    df["path"] = df.filename.map(by_name)
    print(f"[IU] frontal {len(proj)}/{n0} images; matched to files: {df.path.notna().sum()}")
    df = df[df.path.notna()].reset_index(drop=True)
    L = pd.DataFrame([iu_codes_to_labels(m, p) for m, p in zip(df.MeSH, df.Problems)])
    out = pd.DataFrame({"image_id": df.filename.values, "path": df.path.values, "pid": df.uid.astype(str).values,
                        "age": np.nan, "sex": np.nan, "view": "UNK", "orig_w": np.nan, "orig_h": np.nan,
                        "split": "trainval"})
    out = pd.concat([out, L], axis=1)
    counts = {l: int(out[l].sum()) for l in IU_LABELS}
    keep = [l for l in IU_LABELS if counts[l] >= min_pos]
    print(f"[IU] positives per label: {counts}\n[IU] labels kept (>= {min_pos} positives): {keep}")
    return out.sort_values("image_id").reset_index(drop=True), keep

VINDR_BOXES = None

def build_vindr(min_pos=100, min_raters=2):
    """VinDr-CXR (Kaggle release, 15,000 training radiographs, each read by 3 of 17 radiologists). A finding is positive when
    at least `min_raters` of the 3 radiologists marked it; findings with fewer than `min_pos` positives are dropped.
    The release has no patient identifier; each image is treated as its own group."""
    global VINDR_BOXES
    root = None
    for d, dirs, files in os.walk(os.environ.get("KAGGLE_INPUT", "/kaggle/input"), followlinks=True):
        if "train.csv" in files and "train" in dirs and any(f.endswith(".png") for f in os.listdir(Path(d, "train"))[:5]):
            root = Path(d); break
    if root is None:
        raise FileNotFoundError("VinDr train.csv + train/*.png not found:\n" + list_inputs())
    tr = pd.read_csv(root / "train.csv")
    wh = tr.groupby("image_id")[["width", "height"]].first()
    ab = tr[tr.class_id != 14]
    nr = ab.groupby(["image_id", "class_name"]).rad_id.nunique().reset_index()
    pos = nr[nr.rad_id >= min_raters]
    ids = np.array(sorted(tr.image_id.unique()))
    out = pd.DataFrame({"image_id": ids, "path": [str(root / "train" / f"{i}.png") for i in ids], "pid": ids,
                        "age": np.nan, "sex": np.nan, "view": "UNK", "orig_w": wh.loc[ids, "width"].values.astype(float),
                        "orig_h": wh.loc[ids, "height"].values.astype(float), "split": "trainval"})
    names = sorted(ab.class_name.unique())
    for l in names:
        out[l] = np.isin(ids, pos.image_id[pos.class_name == l].values).astype(float)
    counts = {l: int(out[l].sum()) for l in names}
    keep = [l for l in names if counts[l] >= min_pos]
    print(f"[VinDr] {len(ids)} images; positives (>= {min_raters} of 3 radiologists): {counts}\n[VinDr] kept: {keep}")
    VINDR_BOXES = ab[ab.class_name.isin(keep)].copy()
    return out[[c for c in out.columns if c not in names or c in keep]].reset_index(drop=True), keep

def patient_split(df, cfg):
    rng = np.random.RandomState(cfg.SPLIT_SEED)
    if (df.split == "test").sum() == 0:
        p = np.array(sorted(df.pid.unique())); rng.shuffle(p)
        df.loc[df.pid.isin(set(p[: int(len(p) * cfg.TEST_FRAC_IF_NO_SPLIT)])), "split"] = "test"
    tv = df.split == "trainval"
    pids = np.array(sorted(df.loc[tv, "pid"].unique())); rng.shuffle(pids)
    nv, nc = int(len(pids) * cfg.VAL_FRAC), int(len(pids) * cfg.CAL_FRAC)
    val, cal, tr = set(pids[:nv]), set(pids[nv:nv + nc]), pids[nv + nc:]
    if cfg.FRACTION < 1:
        tr = tr[: max(1, int(len(tr) * cfg.FRACTION))]
    tr = set(tr)
    df.loc[tv & df.pid.isin(val), "split"] = "val"
    df.loc[tv & df.pid.isin(cal), "split"] = "calib"
    df.loc[tv & df.pid.isin(tr), "split"] = "train"
    df = df[df.split != "trainval"].reset_index(drop=True)
    for s, cap in [("train", cfg.MAX_TRAIN_IMAGES), ("val", cfg.MAX_EVAL_IMAGES), ("calib", cfg.MAX_EVAL_IMAGES),
                   ("test", cfg.MAX_EVAL_IMAGES)]:
        k = df.split == s
        if cap and k.sum() > cap:
            cnt = df[k].groupby("pid").size().sample(frac=1, random_state=cfg.SPLIT_SEED)
            chosen = set(cnt.index[cnt.cumsum() <= cap])
            df = df[~k | df.pid.isin(chosen)].reset_index(drop=True)
    for s in ["train", "val", "calib", "test"]:
        assert not (set(df.pid[df.split == s]) & set(df.pid[(df.split != s)])), f"patient leakage in {s}"
    print(df.split.value_counts().to_dict())
    return df

def load_resize(path, S):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img is not None and img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img is None:
        raise IOError(path)
    return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)

def build_cache(df, cfg):
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    S, N = cfg.IMG_SIZE, len(df)
    import hashlib
    key = hashlib.md5("".join(df.path.tolist()).encode()).hexdigest()[:10]
    path = Path(cfg.CACHE_DIR) / f"{cfg.DATASET}_{S}_{N}_{key}.u8"
    done = path.with_suffix(".done")
    if not done.exists():
        from multiprocessing import Pool
        mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(N, S, S))
        t0 = time.time()
        with Pool(max(1, cfg.NUM_WORKERS)) as pool:
            for i, img in enumerate(pool.imap(partial(load_resize, S=S), df.path.tolist(), chunksize=64)):
                mm[i] = img
                if i % 10000 == 0:
                    print(f"cache {i}/{N}  {time.time() - t0:.0f}s")
        mm.flush(); del mm; done.touch()
    return str(path)

def make_meta(df):
    age = df.age.fillna(0.5).values.astype(np.float32)
    sex = np.stack([(df.sex == "M").values, (df.sex == "F").values], 1).astype(np.float32)
    view = np.stack([(df.view == "PA").values, (df.view == "AP").values], 1).astype(np.float32)
    return np.concatenate([age[:, None], sex, view], 1)

class CXRDataset(Dataset):
    def __init__(self, df, labels, S, cache=None, n_cache=None):
        y = df[labels].values.astype(np.float32)
        self.M = (y >= 0).astype(np.float32)
        self.Y = np.clip(y, 0, 1)
        self.meta = make_meta(df)
        self.paths = df.path.values
        self.cidx = df.cache_idx.values if (cache and "cache_idx" in df) else None
        self.cache, self.n_cache, self.S, self.mm = cache, n_cache, S, None
        self.pids = df.pid.values
        self.orig_wh = df[["orig_w", "orig_h"]].fillna(1024).values if "orig_w" in df else np.full((len(df), 2), 1024.0)
        self.image_ids = df.image_id.values

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        if self.cidx is not None:
            if self.mm is None:
                self.mm = np.memmap(self.cache, dtype=np.uint8, mode="r", shape=(self.n_cache, self.S, self.S))
            img = np.array(self.mm[self.cidx[i]])
        else:
            img = load_resize(self.paths[i], self.S)
        return (torch.from_numpy(img)[None], torch.from_numpy(self.Y[i]), torch.from_numpy(self.M[i]),
                torch.from_numpy(self.meta[i]), i)

def gpu_aug(x, s=1.0):
    B, dev = x.size(0), x.device
    r = lambda: torch.rand(B, device=dev) * 2 - 1
    ang, sc, tx, ty = r() * math.radians(7) * s, 1 + r() * 0.08 * s, r() * 0.05 * s, r() * 0.05 * s
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    mu = x.mean((2, 3), keepdim=True)
    x = (x - mu) * (1 + r() * 0.15 * s).view(B, 1, 1, 1) + mu + (r() * 0.06 * s).view(B, 1, 1, 1)
    x = x.clamp(0, 1) ** torch.exp(r() * 0.15 * s).view(B, 1, 1, 1)
    return x

def blur(x, S):
    k = max(3, (S // 8) | 1)
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)

_PRIOR_CACHE = {}

def anatomical_log_prior(h, w, device, variant=None):
    """Spatial prior pi used by the partition. variant None = the training variant CFG.SPATIAL; 'default' = the
    anatomical prior (used for all evaluation masks, so every model is tested on the same regions)."""
    variant = CFG.SPATIAL if variant is None else variant
    key = (h, w, str(device), variant)
    if key not in _PRIOR_CACHE:
        v = torch.linspace(0, 1, h, device=device)[:, None]
        u = torch.linspace(0, 1, w, device=device)[None, :]
        g = lambda cu, cv, su, sv: torch.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))
        du, dv = (0.18, 0.25) if variant == "shift" else (0.0, 0.0)   # 'shift': every region displaced (incorrect prior)
        P = torch.stack([g(0.30 + du, 0.45 + dv, 0.12, 0.22), g(0.70 + du, 0.45 + dv, 0.12, 0.22),
                         g(0.52 + du, 0.58 + dv, 0.09, 0.24), torch.full((h, w), 0.15, device=device)]) + 1e-4
        if variant == "uniform":
            P = torch.ones(4, h, w, device=device)
        _PRIOR_CACHE[key] = (P / P.sum(0, keepdim=True)).log()
    return _PRIOR_CACHE[key]

def default_prior(h, w, device):
    return anatomical_log_prior(h, w, device, "default")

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
        kw = {"img_size": cfg.IMG_SIZE} if "vit" in cfg.BACKBONE else {}
        if getattr(cfg, "DROP_PATH", 0) > 0:
            kw["drop_path_rate"] = cfg.DROP_PATH
        self.backbone = timm.create_model(cfg.BACKBONE, pretrained=cfg.PRETRAINED, num_classes=0, global_pool="", **kw)
        self.nf = self.backbone.num_features

    def features(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.MEAN.to(x)) / self.STD.to(x)
        Fm = self.backbone.forward_features(x)
        if Fm.ndim == 3:  # ViT tokens -> grid
            Fm = Fm[:, getattr(self.backbone, "num_prefix_tokens", 1):]
            s = int(round(Fm.shape[1] ** 0.5)); Fm = Fm.transpose(1, 2).reshape(Fm.shape[0], -1, s, s)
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

class MeanPool(nn.Module):
    def forward(self, x):
        return x.mean((2, 3))

class BaselineNet(_Base):
    def __init__(self, cfg, C, *a, **k):
        super().__init__(); self._backbone(cfg)
        self.pool = MeanPool() if "vit" in cfg.BACKBONE else GeM()
        self.head = nn.Sequential(nn.LayerNorm(self.nf), nn.Dropout(0.3), nn.Linear(self.nf, C))
        self.mc_dropouts = [m for m in self.head.modules() if isinstance(m, nn.Dropout)]

    def encode(self, x):
        return self.pool(self.features(x)), None

    def heads(self, f, meta, meta_keep=None):
        return {"logits": self.head(f)}

class PlainMoE(_Base):
    """Reviewer-requested control: same encoder and GeM, 4 generic experts, image-level gate, no anatomy/priors/CF."""
    def __init__(self, cfg, C, *a, **k):
        super().__init__(); self._backbone(cfg)
        self.pool = GeM(); d = cfg.D
        self.proj = nn.Sequential(nn.LayerNorm(self.nf), nn.Linear(self.nf, d))
        self.experts = nn.ModuleList([Expert(d, C) for _ in range(4)])
        self.gate = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 4))
        self.mc_dropouts = [m for m in self.modules() if isinstance(m, nn.Dropout)]

    def encode(self, x):
        return self.pool(self.features(x)), None

    def heads(self, f, meta, meta_keep=None):
        h = self.proj(f); Z = torch.stack([e(h) for e in self.experts], 1).float()
        g = F.softmax(self.gate(h).float(), -1)
        return {"logits": (g[:, :, None] * Z).sum(1), "Z_plain": Z}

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

def masked_bce(z, y, m):
    return (F.binary_cross_entropy_with_logits(z.float(), y, reduction="none") * m).sum() / m.sum().clamp(min=1)

def sym_bern_kl(z1, z2):
    z1, z2 = z1.float(), z2.float()
    p, q = torch.sigmoid(z1), torch.sigmoid(z2)
    l1, l2, n1, n2 = F.logsigmoid(z1), F.logsigmoid(z2), F.logsigmoid(-z1), F.logsigmoid(-z2)
    return (p * (l1 - l2) + (1 - p) * (n1 - n2) + q * (l2 - l1) + (1 - q) * (n2 - n1)).mean()

def trace_losses(model, x, y, m, meta, cfg, epoch):
    ab, S, B = set(cfg.ABLATE), x.size(-1), x.size(0)
    v1, v2 = gpu_aug(x), gpu_aug(x)
    keep = torch.rand(B, 1, device=x.device) > cfg.META_DROP
    o1, o2 = model(v1, meta, keep), model(v2, meta, keep)
    L = {}
    L["cls"] = 0.5 * (masked_bce(o1["logits"], y, m) + masked_bce(o2["logits"], y, m))
    K = o1["expert_logits"].size(1)
    L["exp"] = sum(masked_bce(o1["expert_logits"][:, k], y, m) for k in range(K)) / K
    cos = F.cosine_similarity(o1["f"].float(), o2["f"].float(), dim=-1)
    if "no_stab" not in ab:
        L["stab"] = (1 - cos).mean() + sym_bern_kl(o1["logits"], o2["logits"])
        tgt = torch.exp(-(1 - cos).detach() / cfg.STAB_TAU)
        L["sh"] = F.mse_loss(o1["s_hat"], tgt) + F.mse_loss(o2["s_hat"], tgt)
    R = F.log_softmax(model.R_logit, -1)
    L["prior"] = (model.R0 * (model.R0.clamp_min(1e-6).log() - R)).sum(-1).mean()
    lp = anatomical_log_prior(o1["logP"].shape[2], o1["logP"].shape[3], x.device)
    L["part"] = (lp.exp() * (lp - o1["logP"])).sum(1).mean()
    if epoch >= cfg.CF_START_EPOCH and not ({"no_cf", "single_expert"} & ab):
        r = torch.randint(0, 3, (B,), device=x.device)
        Mk = o1["logP"].exp()[torch.arange(B), r].detach()[:, None]
        Mk = F.interpolate(Mk, size=(S, S), mode="bilinear", align_corners=False)
        Mk = (Mk / Mk.amax((2, 3), keepdim=True).clamp_min(1e-6)).to(v1.dtype)
        xcf = v1 * (1 - Mk) + blur(v1, S) * Mk
        ocf = model(xcf, meta, keep)
        delta = o1["logits"] - ocf["logits"]
        gr = o1["gate"][torch.arange(B), :, r + 1].detach()
        L["nec"] = (y * m * F.relu(cfg.CF_MARGIN * gr - delta)).sum() / (y * m).sum().clamp(min=1)
        inv_w = (gr < cfg.CF_INV_TAU).float() * m
        L["inv"] = (inv_w * F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")).sum() / inv_w.sum().clamp(min=1)
    if "gatesup" in ab:   # comparator: per-image gate supervised towards the label-region prior (KL(R0 || g))
        g1 = o1["gate"].float().clamp_min(1e-6)
        L["gs"] = (model.R0[None] * (model.R0.clamp_min(1e-6).log()[None] - g1.log())).sum(-1).mean()
    if "routeent" in ab:  # comparator: sparse routing, per-image gate entropy penalty
        g1 = o1["gate"].float().clamp_min(1e-6)
        L["ent"] = -(g1 * g1.log()).sum(-1).mean()
    w = {"cls": 1, "exp": cfg.W_EXP, "stab": cfg.W_STAB, "sh": cfg.W_SH, "prior": cfg.W_PRIOR, "part": cfg.W_PART,
         "nec": cfg.W_CF, "inv": cfg.W_CF * cfg.W_INV, "gs": cfg.W_GATESUP, "ent": cfg.W_ROUTE_ENT}
    return sum(w[k] * v for k, v in L.items()), {k: float(v) for k, v in L.items()}

def baseline_losses(model, x, y, m, meta, cfg, epoch):
    o = model(gpu_aug(x), meta)
    l = masked_bce(o["logits"], y, m)
    return l, {"cls": float(l)}

_ALLOWED = {}

def allowed_masks(R0, S, device):
    """RRR annotation masks: for label c, the union (max) of the fixed anatomical regions that carry at least half of the
    largest regional prior weight; labels whose prior favours the global expert are unconstrained (mask = 1)."""
    key = (S, str(device))
    if key not in _ALLOWED:
        lp = default_prior(S, S, device).exp()[:3]; lp = lp / lp.amax((1, 2), keepdim=True)
        A = []
        for c in range(R0.size(0)):
            r = R0[c].to(device)
            if r[0] >= r[1:].max():
                A.append(torch.ones(S, S, device=device)); continue
            sel = r[1:] >= 0.5 * r[1:].max()
            A.append(lp[sel].amax(0))
        _ALLOWED[key] = torch.stack(A)
    return _ALLOWED[key]

def rrr_losses(model, x, y, m, meta, cfg, epoch):
    """Right for the right reasons (Ross et al. 2017) with anatomical masks: penalise the share of input-gradient energy
    of the log-likelihood of one random label per batch that falls outside that label's allowed regions.
    The classification loss uses the whole batch in mixed precision; the gradient penalty (double backward) is computed in
    float32 on the first 12 images of the batch, because in float16 the second-order gradients overflowed and the
    gradient scaler then skipped every optimiser step (first IU run of this comparator, AUROC 0.57-0.73, not reported).
    The denominator is not detached: with a detached denominator the penalty could be lowered by shrinking every input
    gradient, the classifier became constant (validation AUROC 0.50 from the first penalised epoch) and those runs are not
    reported."""
    xa = gpu_aug(x)
    o = model(xa, meta); z = o["logits"].float()
    l = masked_bce(z, y, m); parts = {"cls": float(l)}
    if epoch >= cfg.CF_START_EPOCH:
        n = min(12, x.size(0)); xs = xa[:n].detach().float().requires_grad_(True)
        with torch.autocast(DEVICE.type, enabled=False):
            zs = model(xs, meta[:n])["logits"].float()
            c = int(torch.randint(0, zs.size(1), (1,)))
            ll = -(F.binary_cross_entropy_with_logits(zs[:, c], y[:n, c], reduction="none") * m[:n, c]).sum()
            g, = torch.autograd.grad(ll, xs, create_graph=True)
            A = allowed_masks(model._R0, x.size(-1), x.device)[c]
            out_e = ((g * (1 - A)) ** 2).sum((1, 2, 3)); tot = (g ** 2).sum((1, 2, 3)).clamp_min(1e-12)   # not detached: a scale-invariant share (v2)
            pen = (out_e / tot).mean()
        l = l + cfg.RRR_LAMBDA * pen; parts["rrr"] = float(pen)
    return l, parts

def plain_moe_losses(model, x, y, m, meta, cfg, epoch):
    o = model(gpu_aug(x), meta)
    l = masked_bce(o["logits"], y, m)
    le = sum(masked_bce(o["Z_plain"][:, k], y, m) for k in range(4)) / 4
    return l + cfg.W_EXP * le, {"cls": float(l), "exp": float(le)}

def macro_auc(Y, M, P):
    a = [roc_auc_score(Y[M[:, c] > 0, c], P[M[:, c] > 0, c]) for c in range(Y.shape[1])
         if 0 < Y[M[:, c] > 0, c].sum() < (M[:, c] > 0).sum()]
    return float(np.mean(a)) if a else float("nan")

def make_loader(ds, cfg, train):
    return DataLoader(ds, batch_size=cfg.BATCH if train else cfg.BATCH * 2, shuffle=train, drop_last=train,
                      num_workers=cfg.NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
                      persistent_workers=cfg.NUM_WORKERS > 0)

def train_model(kind, cfg, ds_tr, ds_va, C, R0, seed, run_dir):
    set_seed(seed)
    model = {"trace": TRACEMoE, "plain_moe": PlainMoE}.get(kind, BaselineNet)(cfg, C, R0).to(DEVICE)
    model._R0 = R0.clone()
    loss_fn = {"trace": trace_losses, "plain_moe": plain_moe_losses, "rrr": rrr_losses}.get(kind, baseline_losses)
    dl = make_loader(ds_tr, cfg, True)
    bb = list(model.backbone.parameters()); ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg.LR_BACKBONE}, {"params": rest, "lr": cfg.LR_HEAD}],
                            weight_decay=cfg.WD)
    tot, warm = cfg.EPOCHS * len(dl), max(1, cfg.WARMUP_EPOCHS * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, tot - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best, bad, hist, ck = -1.0, 0, [], Path(run_dir) / f"{kind}_best.pt"
    for ep in range(cfg.EPOCHS):
        model.train(); t0, agg, n = time.time(), defaultdict(float), 0
        for x, y, m, meta, _ in dl:
            x = x.to(DEVICE, non_blocking=True).float() / 255
            y, m, meta = y.to(DEVICE), m.to(DEVICE), meta.to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                loss, parts = loss_fn(model, x, y, m, meta, cfg, ep)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in parts.items():
                agg[k] += v
            n += 1
        pv = predict(model, ds_va, cfg, mc=0)
        auc = macro_auc(pv["Y"], pv["M"], 1 / (1 + np.exp(-pv["logits"])))
        rec = {"epoch": ep, "val_macro_auroc": auc, "sec": time.time() - t0, **{k: v / max(n, 1) for k, v in agg.items()}}
        hist.append(rec); print(kind, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        if auc > best:
            best, bad = auc, 0; torch.save(model.state_dict(), ck)
        else:
            bad += 1
            if bad >= cfg.PATIENCE:
                print("early stop"); break
    model.load_state_dict(torch.load(ck, map_location=DEVICE))
    pd.DataFrame(hist).to_csv(Path(run_dir) / f"{kind}_history.csv", index=False)
    return model

@torch.no_grad()
def predict(model, ds, cfg, mc=0):
    model.eval(); out = defaultdict(list)
    for x, y, m, meta, idx in make_loader(ds, cfg, False):
        x, meta = x.to(DEVICE, non_blocking=True).float() / 255, meta.to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            f, logP = model.encode(x)
            o = model.heads(f, meta)
            if mc > 0:
                model.set_mc(True)
                out["mc"].append(torch.stack([model.heads(f, meta)["logits"].float() for _ in range(mc)]).cpu())
                model.set_mc(False)
        out["logits"].append(o["logits"].float().cpu())
        for k in ["gate", "s_hat", "expert_logits"]:
            if k in o:
                out[k].append(o[k].float().cpu())
    res = {k: torch.cat(v, 1 if k == "mc" else 0).numpy() for k, v in out.items()}
    res.update(Y=ds.Y, M=ds.M, pid=ds.pids, image_id=ds.image_ids, meta=ds.meta, orig_wh=ds.orig_wh)
    return res

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))
Hb = lambda p: -(np.clip(p, 1e-7, 1) * np.log(np.clip(p, 1e-7, 1)) + np.clip(1 - p, 1e-7, 1) * np.log(np.clip(1 - p, 1e-7, 1)))

def mc_stack(pr):
    return pr["mc"] if "mc" in pr else pr["logits"][None]

def fit_temperature(pr):
    Z, Y, M = mc_stack(pr), pr["Y"], pr["M"]
    T = np.ones(Y.shape[1])
    for c in range(Y.shape[1]):
        k = M[:, c] > 0
        if Y[k, c].sum() == 0:
            continue
        nll = lambda lt: -np.mean(Y[k, c] * np.log(np.clip(sig(Z[:, k, c] / np.exp(lt)).mean(0), 1e-7, 1)) +
                                  (1 - Y[k, c]) * np.log(np.clip(1 - sig(Z[:, k, c] / np.exp(lt)).mean(0), 1e-7, 1)))
        T[c] = np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)
    return T

def decompose(pr, T):
    pt = sig(mc_stack(pr) / T[None, None]); pbar = pt.mean(0)
    total, alea = Hb(pbar), Hb(pt).mean(0)
    epi = np.clip(total - alea, 0, None)
    if "expert_logits" in pr:
        pk = sig(pr["expert_logits"] / T[None, None]); g = pr["gate"].transpose(0, 2, 1)
        conf = np.clip(Hb((g * pk).sum(1)) - (g * Hb(pk)).sum(1), 0, None)
    else:
        conf = np.zeros_like(pbar)
    return {"p": pbar, "p_raw": sig(pr["logits"]), "total": total, "alea": alea, "epi": epi, "conf": conf}

def conformal_q(s, alpha):
    n = len(s)
    if n == 0:
        return np.inf
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(s)[k - 1]

class EvidenceAdaptiveConformal:
    def __init__(self, alpha, lam, scale_e, scale_c, budget):
        self.alpha, self.lam, self.se, self.sc, self.budget = alpha, lam, scale_e, scale_c, budget

    def sigma(self, d):
        return np.exp(self.lam * 0.5 * (d["epi"] / self.se + d["conf"] / self.sc))

    def scores(self, d):
        s = self.sigma(d); return (1 - d["p"]) / s, d["p"] / s

    def fit(self, d, Y, M):
        s1, s0 = self.scores(d); C = Y.shape[1]
        self.q1, self.q0, self.qconf, self.n = np.zeros(C), np.zeros(C), np.zeros(C), []
        for c in range(C):
            k = M[:, c] > 0
            self.q1[c] = conformal_q(s1[k & (Y[:, c] == 1), c], self.alpha)
            self.q0[c] = conformal_q(s0[k & (Y[:, c] == 0), c], self.alpha)
            self.qconf[c] = np.quantile(d["conf"][k, c], 1 - self.budget) if (self.budget > 0 and k.any() and d["conf"][k, c].max() > 0) else np.inf
            self.n.append((int((Y[k, c] == 1).sum()), int((Y[k, c] == 0).sum())))
        return self

    def decide(self, d):
        s1, s0 = self.scores(d)
        in1, in0 = s1 <= self.q1[None], s0 <= self.q0[None]
        size = in1.astype(int) + in0.astype(int)
        dec = np.where(size == 1, 0, np.where(size == 2, 1, 2))
        dec = np.where(d["conf"] > self.qconf[None], 2, dec)
        return dec, in1.astype(int), in0, in1

def conformal_report(cp, d, Y, M, labels):
    dec, yhat, in0, in1 = cp.decide(d); rows = []
    for c, l in enumerate(labels):
        k = M[:, c] > 0; y = Y[k, c]; dd = dec[k, c]
        cov = np.where(y == 1, in1[k, c], in0[k, c])
        pos = y == 1
        x, n = int(cov[pos].sum()), int(pos.sum())
        lo = np.nan if n == 0 else (0.0 if x == 0 else stats.beta.ppf(0.025, x, n - x + 1))
        hi = np.nan if n == 0 else (1.0 if x == n else stats.beta.ppf(0.975, x + 1, n - x))
        auto = dd == 0
        rows.append({"label": l, "n_pos": int(pos.sum()), "coverage": cov.mean(),
                     "coverage_pos(sens_guarantee)": cov[pos].mean() if pos.sum() else np.nan,
                     "cov_pos_CI_low": lo, "cov_pos_CI_high": hi,
                     "coverage_neg": cov[~pos].mean(), "predict_rate": auto.mean(),
                     "review_rate": (dd == 1).mean(), "abstain_rate": (dd == 2).mean(),
                     "auto_accuracy": (yhat[k, c][auto] == y[auto]).mean() if auto.sum() else np.nan,
                     "auto_FNR": ((yhat[k, c] == 0) & auto & pos).sum() / max(pos.sum(), 1)})
    df = pd.DataFrame(rows)
    study = np.where((dec == 2).any(1), "ABSTAIN", np.where((dec == 1).any(1), "REVIEW", "PREDICT"))
    return df, dec, pd.Series(study).value_counts(normalize=True).to_dict()

def cluster_boot(pids, B, seed=0):
    rng = np.random.RandomState(seed)
    _, inv = np.unique(pids, return_inverse=True)
    order = np.argsort(inv, kind="stable"); counts = np.bincount(inv)
    groups = np.split(order, np.cumsum(counts)[:-1])
    return [np.concatenate([groups[g] for g in rng.randint(0, len(groups), len(groups))]).astype(np.int32) for _ in range(B)]

def ci(vals):
    v = np.asarray(vals, float); v = v[~np.isnan(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)

def delong(y, p1, p2):
    order = np.argsort(-y, kind="stable"); m = int(y.sum()); n = len(y) - m
    P = np.vstack([p1, p2])[:, order]
    tx = np.array([stats.rankdata(p[:m]) for p in P]); ty = np.array([stats.rankdata(p[m:]) for p in P])
    tz = np.array([stats.rankdata(p) for p in P])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    Sm = np.cov(v01) / m + np.cov(v10) / n
    var = Sm[0, 0] + Sm[1, 1] - 2 * Sm[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj; return out

def ece(y, p, bins=15, adaptive=False):
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -1e-9, 1 + 1e-9
    else:
        edges = np.linspace(0, 1 + 1e-9, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); e = 0.0
    for b in range(bins):
        k = idx == b
        if k.any():
            e += k.mean() * abs(y[k].mean() - p[k].mean())
    return e

def calib_metrics(Y, M, P):
    r = defaultdict(list)
    for c in range(Y.shape[1]):
        k = M[:, c] > 0; y, p = Y[k, c], np.clip(P[k, c], 1e-7, 1 - 1e-7)
        r["ECE"].append(ece(y, p)); r["aECE"].append(ece(y, p, adaptive=True))
        r["Brier"].append(np.mean((p - y) ** 2)); r["NLL"].append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {k: float(np.mean(v)) for k, v in r.items()}

def aurc(conf, err):
    o = np.argsort(-conf, kind="stable"); risk = np.cumsum(err[o]) / np.arange(1, len(err) + 1)
    r = err.mean(); opt = r + (1 - r) * np.log(1 - r + 1e-12)
    return risk.mean(), risk.mean() - opt, risk

def f1_thresholds(Y, M, P):
    th = np.full(Y.shape[1], 0.5)
    for c in range(Y.shape[1]):
        k = M[:, c] > 0; y, p = Y[k, c], P[k, c]
        if y.sum() == 0:
            continue
        cand = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
        f1 = [2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + y.sum(), 1) for t in cand]
        th[c] = cand[int(np.argmax(f1))]
    return th

def per_class_table(Y, M, P, th, labels, boots):
    rows = []
    for c, l in enumerate(labels):
        k = M[:, c] > 0; y, p = Y[k, c], P[k, c]; yh = p >= th[c]
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        bs = []
        for b in boots:
            bb = b[k[b]]; yb = Y[bb, c]
            bs.append(roc_auc_score(yb, P[bb, c]) if 0 < yb.sum() < len(yb) else np.nan)
        lo, hi = ci(bs)
        tp, fp, fn, tn = (yh & (y == 1)).sum(), (yh & (y == 0)).sum(), (~yh & (y == 1)).sum(), (~yh & (y == 0)).sum()
        rows.append({"label": l, "n_pos": int(y.sum()), "prevalence": y.mean(), "AUROC": auc, "AUROC_CI_low": lo,
                     "AUROC_CI_high": hi, "AUPRC": average_precision_score(y, p) if y.sum() else np.nan,
                     "F1": 2 * tp / max(2 * tp + fp + fn, 1), "Sensitivity": tp / max(tp + fn, 1),
                     "Specificity": tn / max(tn + fp, 1)})
    return pd.DataFrame(rows)

def boot_macro_auc(Y, M, P, boots):
    return ci([macro_auc(Y[b], M[b], P[b]) for b in boots])

RNG_FAITH = np.random.RandomState(0)
FAITH_EXTRA = defaultdict(list)

@torch.no_grad()
def counterfactual_eval(model, ds, idx, cfg):
    model.eval(); S = cfg.IMG_SIZE; G, D, Pp = [], [], []
    sub = torch.utils.data.Subset(ds, idx)
    for x, y, m, meta, _ in make_loader(sub, cfg, False):
        x, meta = x.to(DEVICE).float() / 255, meta.to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            o = model(x, meta); z0 = o["logits"].float(); Pm = o["logP"].exp(); deltas, drand = [], []
            for r in range(4):
                Mk = F.interpolate(Pm[:, r:r + 1], size=(S, S), mode="bilinear", align_corners=False)
                Mk = (Mk / Mk.amax((2, 3), keepdim=True).clamp_min(1e-6)).to(x.dtype)
                if r == 3:
                    dsham = z0 - model(x * (1 - Mk) + blur(x, S) * Mk, meta)["logits"].float(); continue
                deltas.append(z0 - model(x * (1 - Mk) + blur(x, S) * Mk, meta)["logits"].float())
                sh = [int(v) for v in RNG_FAITH.randint(S // 5, S - S // 5, 2)]
                Mr = torch.roll(Mk, shifts=(sh[0], sh[1]), dims=(2, 3))
                drand.append(z0 - model(x * (1 - Mr) + blur(x, S) * Mr, meta)["logits"].float())
            # controls (MLJ revision): (i) the fixed spatial prior pi as mask, identical for every image;
            # (ii) the partition of the most similar other image in the batch (matched donor), so the mask is
            # anatomically plausible but not computed from this image.
            lp = default_prior(Pm.shape[2], Pm.shape[3], Pm.device).exp().float()
            lpt = anatomical_log_prior(Pm.shape[2], Pm.shape[3], Pm.device).exp().float()
            Pq = Pm.float()
            FAITH_EXTRA["part_tv_default"].append((0.5 * (Pq - lp[None]).abs().sum(1)).mean((1, 2)).cpu())
            FAITH_EXTRA["part_tv_train"].append((0.5 * (Pq - lpt[None]).abs().sum(1)).mean((1, 2)).cpu())
            FAITH_EXTRA["part_argmax_agree_default"].append((Pq.argmax(1) == lp.argmax(0)[None]).float().mean((1, 2)).cpu())
            Pf = Pm[:, :3].float().flatten(1); B_ = Pf.size(0)
            if B_ > 1:
                dist = torch.cdist(Pf, Pf); dist.fill_diagonal_(float("inf")); donor = dist.argmin(1)
                ddon = dist.gather(1, donor[:, None]).squeeze(1)
            else:
                donor = torch.zeros(1, dtype=torch.long, device=Pf.device); ddon = torch.zeros(1, device=Pf.device)
            dprior, dmatch = [], []
            for r in range(3):
                Mp = F.interpolate(lp[None, r:r + 1], size=(S, S), mode="bilinear", align_corners=False)
                Mp = (Mp / Mp.amax().clamp_min(1e-6)).to(x.dtype).expand(B_, -1, -1, -1)
                dprior.append(z0 - model(x * (1 - Mp) + blur(x, S) * Mp, meta)["logits"].float())
                Md = F.interpolate(Pm[donor, r:r + 1], size=(S, S), mode="bilinear", align_corners=False)
                Md = (Md / Md.amax((2, 3), keepdim=True).clamp_min(1e-6)).to(x.dtype)
                dmatch.append(z0 - model(x * (1 - Md) + blur(x, S) * Md, meta)["logits"].float())
        G.append(o["gate"][..., 1:].float().cpu()); D.append(torch.stack(deltas, -1).cpu()); Pp.append(torch.sigmoid(z0).cpu())
        FAITH_EXTRA["Drand"].append(torch.stack(drand, -1).cpu()); FAITH_EXTRA["Dsham"].append(dsham.cpu())
        FAITH_EXTRA["Dprior"].append(torch.stack(dprior, -1).cpu()); FAITH_EXTRA["Dmatch"].append(torch.stack(dmatch, -1).cpu())
        FAITH_EXTRA["donor_dist"].append(ddon.float().cpu())
    return torch.cat(G).numpy(), torch.cat(D).numpy(), torch.cat(Pp).numpy()

def faithfulness_report(G, D, P, th, labels):
    pos = P >= th[None]
    g, d = G[pos], D[pos]
    rho, prho = stats.spearmanr(g.ravel(), d.ravel()) if len(g) > 2 else (np.nan, np.nan)
    agree = (g.argmax(1) == d.argmax(1))
    bt = stats.binomtest(int(agree.sum()), len(agree), 1 / 3, alternative="greater") if len(agree) else None
    per = []
    for c, l in enumerate(labels):
        k = pos[:, c]
        if k.sum() > 5:
            r, pr = stats.spearmanr(G[k, c].ravel(), D[k, c].ravel())
            per.append({"label": l, "n": int(k.sum()), "spearman": r, "p": pr,
                        "top_region_agreement": float((G[k, c].argmax(1) == D[k, c].argmax(1)).mean())})
    return {"spearman_gate_vs_logit_drop": rho, "spearman_p": prho, "n_pairs": int(len(g)),
            "top_region_agreement": float(agree.mean()) if len(agree) else np.nan, "chance": 1 / 3,
            "binomial_p": bt.pvalue if bt else np.nan}, pd.DataFrame(per)

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def fig_reliability(Y, M, P_raw, P_cal, path):
    fig, ax = plt.subplots(figsize=(4, 4)); k = M > 0
    for P, ls, lab in [(P_raw, "--", "Uncalibrated"), (P_cal, "-", "Temperature-scaled")]:
        y, p = Y[k], P[k]; e = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, e) - 1, 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
        ax.plot(xs, ys, ls, color="black", marker="o", ms=3, label=lab)
    ax.plot([0, 1], [0, 1], ":", color="gray"); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def fig_risk_coverage(curves, path):
    fig, ax = plt.subplots(figsize=(4.5, 3.5)); styles = ["-", "--", ":", "-."]
    for (name, risk), ls in zip(curves.items(), styles):
        cov = np.linspace(0, 1, len(risk) + 1)[1:]; ax.plot(cov, risk, ls, color="black", label=name)
    ax.set_xlabel("Coverage"); ax.set_ylabel("Selective risk (macro)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def fig_matrix(Mx, rows, cols, title, path):
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(cols), 0.4 * len(rows) + 1))
    ax.imshow(Mx, cmap="Greys", vmin=0, vmax=max(1e-6, Mx.max()), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if Mx[i, j] > 0.6 * Mx.max() else "black")
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def fig_decisions(cdf, path):
    fig, ax = plt.subplots(figsize=(7, 3.2)); x = np.arange(len(cdf)); bottom = np.zeros(len(cdf))
    for col, hatch, lab in [("predict_rate", "", "Predict"), ("review_rate", "///", "Review"), ("abstain_rate", "xxx", "Abstain")]:
        ax.bar(x, cdf[col], bottom=bottom, color="white", edgecolor="black", hatch=hatch, label=lab); bottom += cdf[col].values
    ax.set_xticks(x, cdf.label, rotation=60, ha="right"); ax.set_ylabel("Fraction of cases")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def selective_curves(d, Y, M, th, sigma=None):
    risks, au, eau = [], [], []
    grid = 200
    for c in range(Y.shape[1]):
        k = M[:, c] > 0; p = d["p"][k, c]; err = ((p >= th[c]) != (Y[k, c] == 1)).astype(float)
        conf = np.abs(p - th[c]) / (sigma[k, c] if sigma is not None else 1.0)
        a, e, risk = aurc(conf, err); au.append(a); eau.append(e)
        risks.append(np.interp(np.linspace(1 / grid, 1, grid), np.arange(1, len(risk) + 1) / len(risk), risk))
    return float(np.mean(au)), float(np.mean(eau)), np.mean(risks, 0)

def evaluate(kind, model, cfg, dsets, labels, R0, run_dir, baseline_test=None):
    out = Path(run_dir) / kind; out.mkdir(parents=True, exist_ok=True)
    mc = cfg.MC_SAMPLES
    pv, pc, pt = (predict(model, dsets[s], cfg, mc=mc) for s in ["val", "calib", "test"])
    T = fit_temperature(pv)
    dv, dc, dt = decompose(pv, T), decompose(pc, T), decompose(pt, T)
    th = f1_thresholds(pv["Y"], pv["M"], dv["p"])
    Y, M, P = pt["Y"], pt["M"], dt["p"]
    boots = cluster_boot(pt["pid"], cfg.N_BOOT, seed=0)
    summary = {"kind": kind, "temperature": T.tolist()}
    tab = per_class_table(Y, M, P, th, labels, boots); tab.to_csv(out / "per_class_metrics.csv", index=False)
    summary["macro_AUROC"] = macro_auc(Y, M, P); summary["macro_AUROC_CI"] = boot_macro_auc(Y, M, P, boots)
    summary["macro_AUPRC"] = float(tab.AUPRC.mean()); summary["macro_F1"] = float(tab.F1.mean())
    summary["calibration_raw"] = calib_metrics(Y, M, dt["p_raw"]); summary["calibration_scaled"] = calib_metrics(Y, M, P)
    eb = [calib_metrics(Y[b], M[b], P[b])["ECE"] for b in boots[:200]]; summary["ECE_CI"] = ci(eb)
    fig_reliability(Y, M, dt["p_raw"], P, out / "fig_reliability.png")
    se = float(np.median(dv["epi"][dv["epi"] > 0])) if (dv["epi"] > 0).any() else 1.0
    sc = float(np.median(dv["conf"][dv["conf"] > 0])) if (dv["conf"] > 0).any() else 1.0
    lam_rows = []
    for lam in (cfg.LAMBDA_GRID if kind == "trace" else [0.0]):
        cp = EvidenceAdaptiveConformal(cfg.ALPHA, lam, se, sc, cfg.ABSTAIN_BUDGET).fit(dv, pv["Y"], pv["M"])
        dec, *_ = cp.decide(dv); lam_rows.append({"lambda": lam, "val_defer_rate": float((dec > 0).mean())})
    lam_df = pd.DataFrame(lam_rows); lam_df.to_csv(out / "lambda_selection_val.csv", index=False)
    lam = float(lam_df.sort_values("val_defer_rate").iloc[0]["lambda"])
    for name, l in ([("standard_mondrian_CP", 0.0), ("evidence_adaptive_CP", lam)] if kind == "trace" else [("standard_mondrian_CP", 0.0)]):
        cp = EvidenceAdaptiveConformal(cfg.ALPHA, l, se, sc, cfg.ABSTAIN_BUDGET).fit(dc, pc["Y"], pc["M"])
        cdf, dec, study = conformal_report(cp, dt, Y, M, labels)
        cdf.to_csv(out / f"conformal_{name}.csv", index=False)
        summary[name] = {"lambda": l, "macro_coverage_pos": float(cdf["coverage_pos(sens_guarantee)"].mean()),
                         "min_class_coverage_pos": float(cdf["coverage_pos(sens_guarantee)"].min()),
                         "predict_rate": float(cdf.predict_rate.mean()), "review_rate": float(cdf.review_rate.mean()),
                         "abstain_rate": float(cdf.abstain_rate.mean()), "auto_accuracy": float(cdf.auto_accuracy.mean()),
                         "study_level": study}
        if name != "standard_mondrian_CP" or kind != "trace":
            fig_decisions(cdf, out / "fig_decisions.png"); final_cp, final_dec = cp, dec
    a0, e0, r0 = selective_curves(dt, Y, M, th)
    a1, e1, r1 = selective_curves(dt, Y, M, th, final_cp.sigma(dt))
    summary["AURC_MSP"], summary["EAURC_MSP"], summary["AURC_evidence"], summary["EAURC_evidence"] = a0, e0, a1, e1
    diffs = []
    for b in boots[:200]:
        db = {k: v[b] for k, v in dt.items()}
        diffs.append(selective_curves(db, Y[b], M[b], th)[0] - selective_curves(db, Y[b], M[b], th, final_cp.sigma(db))[0])
    summary["AURC_gain_CI"] = ci(diffs); summary["AURC_gain_p"] = float(min(1.0, 2 * min(np.mean(np.array(diffs) <= 0), np.mean(np.array(diffs) >= 0))))
    fig_risk_coverage({"Confidence |p-t|": r0, "Evidence-normalised": r1}, out / "fig_risk_coverage.png")
    if baseline_test is not None:
        rows = []
        for c, l in enumerate(labels):
            k = M[:, c] > 0
            a, b, z, p = delong(Y[k, c], P[k, c], baseline_test[k, c]); rows.append({"label": l, "AUROC_TRACE": a, "AUROC_base": b, "z": z, "p": p})
        dl = pd.DataFrame(rows); dl["p_holm"] = holm(dl.p.values); dl.to_csv(out / "delong_vs_baseline.csv", index=False)
        dd = [macro_auc(Y[b], M[b], P[b]) - macro_auc(Y[b], M[b], baseline_test[b]) for b in boots]
        summary["macro_AUROC_gain_vs_baseline"] = summary["macro_AUROC"] - macro_auc(Y, M, baseline_test)
        summary["macro_AUROC_gain_CI"] = ci(dd); summary["n_classes_sig_holm"] = int((dl.p_holm < 0.05).sum())
    if kind == "trace":
        fig_matrix(pt["gate"].mean(0), labels, EXPERTS, "Mean arbitration weight", out / "fig_gate.png")
        Rl = torch.softmax(model.R_logit.detach().cpu(), -1).numpy()
        fig_matrix(np.abs(Rl - R0.numpy()), labels, EXPERTS, "|Learned - prior| relevance", out / "fig_relevance_shift.png")
        pd.DataFrame(Rl, index=labels, columns=EXPERTS).to_csv(out / "learned_relevance.csv")
        rng = np.random.RandomState(0); idx = rng.choice(len(dsets["test"]), min(cfg.N_FAITH, len(dsets["test"])), replace=False)
        G, D, Pp = counterfactual_eval(model, dsets["test"], idx, cfg)
        fs, fper = faithfulness_report(G, D, Pp, th, labels); summary["faithfulness"] = fs; fper.to_csv(out / "faithfulness_per_class.csv", index=False)
        unc = pd.DataFrame({"label": labels, **{k: dt[k].mean(0) for k in ["alea", "epi", "conf"]}})
        unc.to_csv(out / "uncertainty_decomposition.csv", index=False)
    extra = {}
    if kind == "trace":
        extra = dict(gate=pt["gate"], faith_G=G, faith_D=D, faith_P=Pp, faith_idx=idx,
                     faith_Drand=torch.cat(FAITH_EXTRA["Drand"]).numpy(), faith_Dsham=torch.cat(FAITH_EXTRA["Dsham"]).numpy(),
                     faith_Dprior=torch.cat(FAITH_EXTRA["Dprior"]).numpy(), faith_Dmatch=torch.cat(FAITH_EXTRA["Dmatch"]).numpy(),
                     faith_donor_dist=torch.cat(FAITH_EXTRA["donor_dist"]).numpy(),
                     part_tv_default=torch.cat(FAITH_EXTRA["part_tv_default"]).numpy(),
                     part_tv_train=torch.cat(FAITH_EXTRA["part_tv_train"]).numpy(),
                     part_argmax_agree_default=torch.cat(FAITH_EXTRA["part_argmax_agree_default"]).numpy(),
                     R_learned=Rl, R0=R0.numpy())
        FAITH_EXTRA.clear()
        extra["ablation"] = json.dumps(inference_ablations(model, cfg, dsets, labels, T, th))
    extra["corruptions"] = json.dumps(corruption_eval(model, cfg, dsets["test"], T))
    pcal = decompose(pc, T)
    np.savez_compressed(out / "test_predictions.npz", p=P, p_raw=dt["p_raw"], Y=Y, M=M, pid=pt["pid"], image_id=pt["image_id"],
                        epi=dt["epi"], conf=dt["conf"], alea=dt["alea"], T=T, th=th, dec=final_dec, lam=final_cp.lam,
                        p_val=dv["p"], Y_val=pv["Y"], M_val=pv["M"], p_cal=pcal["p"], Y_cal=pc["Y"], M_cal=pc["M"],
                        conf_cal=pcal["conf"], epi_cal=pcal["epi"], **extra)
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("temperature",)}, indent=1, default=str)[:3000], flush=True)
    return summary, P, T, final_cp

ABL_VARIANTS = [[], ["no_anat"], ["no_asym"], ["no_rel"], ["no_stab"], ["no_rel", "no_stab"], ["no_meta"],
                ["uniform_gate"], ["single_expert"], ["drop_G"], ["drop_RL"], ["drop_LL"], ["drop_CM"]]

def inference_ablations(model, cfg, dsets, labels, T, th):
    rows, ab0 = [], set(model.ab)
    for v in ABL_VARIANTS:
        model.ab = set(v) | ab0
        pt = predict(model, dsets["test"], cfg, mc=0); p = sig(pt["logits"] / T[None])
        Y, M = pt["Y"], pt["M"]; yh = p >= th[None]
        f1 = np.mean([2 * (yh[:, c] & (Y[:, c] == 1)).sum() / max(yh[:, c].sum() + Y[:, c].sum(), 1) for c in range(Y.shape[1])])
        rows.append({"variant": "+".join(v) or "full", "macro_AUROC": macro_auc(Y, M, p), "macro_F1": float(f1)})
    model.ab = ab0
    print(pd.DataFrame(rows).to_string()); return rows

def _corrupt(x, kind, S):
    g = torch.Generator(device=x.device); g.manual_seed(0)
    if kind == "gauss_noise":
        return (x + 0.05 * torch.randn(x.shape, generator=g, device=x.device)).clamp(0, 1)
    if kind == "blur":
        return F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
    if kind == "low_contrast":
        mu = x.mean((2, 3), keepdim=True); return (x - mu) * 0.6 + mu
    if kind == "gamma":
        return x.clamp(1e-4, 1) ** 1.5
    if kind == "downsample":
        return F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False), size=(S, S), mode="bilinear", align_corners=False)
    if kind == "rotation":
        a = math.radians(10); th = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]], device=x.device, dtype=x.dtype)
        return F.grid_sample(x, F.affine_grid(th[None].expand(x.size(0), -1, -1), x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return x

@torch.no_grad()
def corruption_eval(model, cfg, ds, T):
    model.eval(); S = cfg.IMG_SIZE; res = {}
    for kind in ["clean", "gauss_noise", "blur", "low_contrast", "gamma", "downsample", "rotation"]:
        Ps = []
        for x, y, m, meta, _ in make_loader(ds, cfg, False):
            x, meta = _corrupt(x.to(DEVICE).float() / 255, kind, S), meta.to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                Ps.append(model(x, meta)["logits"].float().cpu())
        p = sig(torch.cat(Ps).numpy() / T[None]); res[kind] = macro_auc(ds.Y, ds.M, p)
    print("corruptions", res); return res

SYNONYMS = {"Pleural Effusion": ["Effusion"], "Effusion": ["Pleural Effusion"], "Lung Lesion": ["Mass", "Nodule"]}

def _map_labels(src, src_labels, labels):
    out = {}
    for l in labels:
        srcs = [l] if l in src_labels else [c for c in SYNONYMS.get(l, []) if c in src_labels]
        if not srcs:
            out[l] = np.full(len(src), -1.0); continue
        V = np.stack([src[c].fillna(0).values.astype(float) for c in srcs], 1)
        out[l] = np.where((V == 1).any(1), 1.0, np.where((V == -1).any(1), -1.0, 0.0))
    return out

def load_external(cfg, labels):
    if cfg.EXTERNAL == "nih":
        try:
            root = find_root(cfg.NIH_ROOT, "Data_Entry_2017.csv")
        except FileNotFoundError:
            print("NIH external set not found (add nih-chest-xrays/data as input) - skipped"); return None, None
        e, nl = build_nih(root); e = e[e.split == "test"]
        if cfg.EXTERNAL_MAX:
            e = e.sample(min(cfg.EXTERNAL_MAX, len(e)), random_state=0)
        base = e[["image_id", "path", "pid", "age", "sex", "view"]].reset_index(drop=True)
        mapped = _map_labels(e.reset_index(drop=True), nl, labels)
        return pd.concat([base, pd.DataFrame(mapped)], axis=1), "nih_chestxray14_test"
    if cfg.EXTERNAL == "vindr":
        # all 15,000 VinDr-CXR radiographs; positive = marked by >= 2 of 3 radiologists, negative = marked by none,
        # masked (-1) when exactly one radiologist marked it. IU findings without a VinDr counterpart are masked.
        root = None
        for d, dirs, files in os.walk(os.environ.get("KAGGLE_INPUT", "/kaggle/input"), followlinks=True):
            if "train.csv" in files and "train" in dirs:
                root = Path(d); break
        if root is None:
            print("VinDr not found - external skipped"); return None, None
        tr = pd.read_csv(root / "train.csv"); ab = tr[tr.class_id != 14]
        nr = ab.groupby(["image_id", "class_name"]).rad_id.nunique()
        ids = np.array(sorted(tr.image_id.unique()))
        base = pd.DataFrame({"image_id": ids, "path": [str(root / "train" / f"{i}.png") for i in ids], "pid": ids,
                             "age": np.nan, "sex": np.nan, "view": "UNK"})
        MAP = {"Atelectasis": ["Atelectasis"], "Cardiomegaly": ["Cardiomegaly"], "Pleural Effusion": ["Pleural effusion"],
               "Lung Opacity": ["Lung Opacity"], "Nodule": ["Nodule/Mass"], "Calcified Granuloma": ["Calcification"]}
        mapped = {}
        for l in labels:
            if l not in MAP:
                mapped[l] = np.full(len(ids), -1.0); continue
            n = np.zeros(len(ids))
            for v in MAP[l]:
                s = nr.xs(v, level="class_name") if v in nr.index.get_level_values(1) else pd.Series(dtype=float)
                n = np.maximum(n, s.reindex(ids).fillna(0).values)
            mapped[l] = np.where(n >= 2, 1.0, np.where(n == 0, 0.0, -1.0))
        return pd.concat([base, pd.DataFrame(mapped)], axis=1), "vindr_cxr_all"
    return None, None

def external_eval(model, cfg, labels, T, cp, run_dir, null_meta=False):
    if not cfg.EXTERNAL:
        return None
    df, name = load_external(cfg, labels)
    if df is None or not len(df):
        return None
    cache = build_cache(df, cfg) if cfg.USE_CACHE else None
    if cache:
        df["cache_idx"] = np.arange(len(df))
    ds = CXRDataset(df, labels, cfg.IMG_SIZE, cache, len(df))
    if null_meta:
        name = name + "_nullmeta"; had = "no_meta" in getattr(model, "ab", set())
        if hasattr(model, "ab"):
            model.ab.add("no_meta")
    pr = predict(model, ds, cfg, mc=cfg.MC_SAMPLES); d = decompose(pr, T)
    if null_meta and hasattr(model, "ab") and not had:
        model.ab.discard("no_meta")
    cdf, dec, study = conformal_report(cp, d, pr["Y"], pr["M"], labels)
    cdf.to_csv(Path(run_dir) / f"external_{name}_conformal.csv", index=False)
    json.dump({"study_level": study, "n": int(len(df))}, open(Path(run_dir) / f"external_{name}_study.json", "w"), indent=1)
    np.savez_compressed(Path(run_dir) / f"external_{name}_predictions.npz", p=d["p"], Y=pr["Y"], M=pr["M"], epi=d["epi"],
                        conf=d["conf"], dec=dec, meta=pr["meta"], pid=pr["pid"].astype(str), image_id=pr["image_id"].astype(str),
                        gate=pr.get("gate", np.zeros(0)))
    rows = []
    for c, l in enumerate(labels):
        k = pr["M"][:, c] > 0; y = pr["Y"][k, c]
        if k.sum() and 0 < y.sum() < len(y):
            rows.append({"label": l, "n": int(k.sum()), "n_pos": int(y.sum()), "AUROC": roc_auc_score(y, d["p"][k, c]),
                         "ECE": ece(y, d["p"][k, c]),
                         **cdf.iloc[c][["coverage_pos(sens_guarantee)", "review_rate", "abstain_rate"]].to_dict()})
    res = pd.DataFrame(rows); res.to_csv(Path(run_dir) / f"external_{name}.csv", index=False)
    print(f"external ({name}):\n", res.to_string(), flush=True); return res

# ===================== Revision analyses on the saved seed-42 checkpoints (AIIM revision 2) =====================
def _prev_dir():
    for d, dirs, files in os.walk(os.environ.get("KAGGLE_INPUT", "/kaggle/input"), followlinks=True):
        if "data_info.json" in files and "trace_moe" in d and Path(d, "pair_seed42").exists():
            return Path(d)
    raise FileNotFoundError("previous run outputs (pair_seed42) not found:\n" + list_inputs())

def _load(kind, ck, cfg, C, R0):
    m = {"trace": TRACEMoE, "plain_moe": PlainMoE}.get(kind, BaselineNet)(cfg, C, R0).to(DEVICE)
    m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval(); return m

def _ckpts(prev):
    return {"trace": ("trace", prev / "pair_seed42" / "trace_best.pt", prev / "pair_seed42" / "trace" / "test_predictions.npz"),
            "nocf": ("trace", prev / "trace_nocf_seed42" / "trace_best.pt", prev / "trace_nocf_seed42" / "trace" / "test_predictions.npz"),
            "baseline": ("baseline", prev / "pair_seed42" / "baseline_best.pt", prev / "pair_seed42" / "baseline" / "test_predictions.npz")}

def _setup_analysis(job):
    cfg = CFG; cfg.BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"; cfg.PRETRAINED = False; cfg.ABLATE = []; cfg.DROP_PATH = 0
    df, labels, R0, dsets = setup_data(cfg)
    out = Path(cfg.OUT) / f"analysis_{job['tag']}"; out.mkdir(parents=True, exist_ok=True)
    return cfg, df, labels, R0, dsets, out, _prev_dir()

def _test_tensor(ds, idx=None):
    idx = np.arange(len(ds)) if idx is None else idx
    X = torch.stack([ds[i][0] for i in idx]).float() / 255
    meta = torch.from_numpy(ds.meta[idx])
    return X, meta

def _inpaint(x, Mk):
    # x: (B,1,S,S) in [0,1]; Mk soft mask (B,1,S,S). OpenCV Telea inpainting of the binarised (>0.5) mask, blended by the soft mask.
    xs = (x[:, 0].cpu().numpy() * 255).astype(np.uint8); ms = Mk[:, 0].float().cpu().numpy()
    out = np.stack([cv2.inpaint(xs[i], (ms[i] > 0.5).astype(np.uint8), 5, cv2.INPAINT_TELEA) for i in range(len(xs))])
    xi = torch.from_numpy(out).float().div(255)[:, None].to(x.device)
    return x * (1 - Mk) + xi * Mk

def _perturb(x, Mk, how, S):
    if how.startswith("blur"):
        k = int(how[4:]) | 1
        return x * (1 - Mk) + F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False) * Mk
    if how == "mean":
        return x * (1 - Mk) + x.mean((2, 3), keepdim=True) * Mk
    if how == "zero":
        return x * (1 - Mk)
    if how == "inpaint":
        return _inpaint(x, Mk)
    raise ValueError(how)

PERTS = ["blur17", "blur33", "blur65", "mean", "zero", "inpaint"]

def _region_masks(model_t, x, meta, S):
    with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
        Pm = model_t(x, meta)["logP"].exp().float()
    Mk = F.interpolate(Pm, size=(S, S), mode="bilinear", align_corners=False)[:, :3]
    return Mk / Mk.amax((2, 3), keepdim=True).clamp_min(1e-6)   # (B,3,S,S)

def _encode_from_features(model, Fm):
    if isinstance(model, TRACEMoE):
        lp = anatomical_log_prior(Fm.shape[2], Fm.shape[3], Fm.device).to(Fm.dtype)
        logits = lp.unsqueeze(0).expand(Fm.size(0), -1, -1, -1)
        if "no_anat" not in model.ab:
            logits = logits + model.part_head(Fm)
        logP = F.log_softmax(logits.float(), 1); w = logP.exp()[:, :3].to(Fm.dtype)
        pooled = torch.einsum("bchw,brhw->brc", Fm, w) / (w.sum((2, 3))[..., None] + 1e-6)
        f = torch.stack([model.proj_g(model.gem(Fm.float()).to(Fm.dtype)), model.proj_lung(pooled[:, 0]) + model.side[0],
                         model.proj_lung(pooled[:, 1]) + model.side[1], model.proj_c(pooled[:, 2])], 1)
        return f
    return model.pool(Fm)

def gradcam_maps(model, x, meta, cls, S):
    x = x.clone().requires_grad_(False)
    with torch.enable_grad():
        Fm = model.features(x).float().detach().requires_grad_(True)
        z = model.heads(_encode_from_features(model, Fm), meta)["logits"].float()
        sel = z[torch.arange(len(cls)), cls].sum()
        g, = torch.autograd.grad(sel, Fm)
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * Fm).sum(1, keepdim=True))
    return F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[:, 0].detach()

def ig_maps(model, x, meta, cls, steps=16):
    # Integrated Gradients, black-image baseline, Riemann midpoint rule; returns |attr| summed over channel.
    tot = torch.zeros_like(x)
    for a in (torch.arange(steps, device=x.device).float() + 0.5) / steps:
        xi = (a * x).detach().requires_grad_(True)
        with torch.enable_grad():
            z = model(xi, meta)["logits"].float()
            g, = torch.autograd.grad(z[torch.arange(len(cls)), cls].sum(), xi)
        tot += g
    return (tot / steps * x).abs()[:, 0].detach()

def _region_share(A, Mk):
    # A (B,S,S) >=0 ; Mk (B,3,S,S) soft masks -> share of attribution mass per region (B,3)
    num = (A[:, None] * Mk).sum((2, 3)); return (num / num.sum(1, keepdim=True).clamp_min(1e-12))

def analysis_xai(job):
    cfg, df, labels, R0, dsets, out, prev = _setup_analysis(job); S = cfg.IMG_SIZE; C = len(labels)
    ck = _ckpts(prev); ds = dsets["test"]; N = len(ds)
    mt = _load(*ck["trace"][:2], cfg, C, R0)
    X, META = _test_tensor(ds)
    rng = np.random.RandomState(0); other = rng.permutation(N)          # mismatched-anatomy donor image
    shifts = rng.randint(S // 5, S - S // 5, size=(N, 3, 2))            # random-location control shifts
    masks = []
    for i in range(0, N, 32):
        masks.append(_region_masks(mt, X[i:i + 32].to(DEVICE), META[i:i + 32].to(DEVICE), S).cpu().half())
    MASK = torch.cat(masks)                                              # (N,3,S,S) from TRACE seed-42 partition
    np.savez_compressed(out / "masks_meta.npz", other=other, shifts=shifts, mask_mean=MASK.float().mean((2, 3)).numpy())
    del mt; torch.cuda.empty_cache()
    for name in ["trace", "nocf", "baseline"]:
        kind, ckp, npz = ck[name]; m = _load(kind, ckp, cfg, C, R0); prev_np = np.load(npz, allow_pickle=True)
        T, th = prev_np["T"], prev_np["th"]
        res = {k: [] for k in ["z0", "gate", "gradcam", "ig_share", "gc_share"] + [f"D_{p}" for p in PERTS] + ["D_rand", "D_mismatch"]}
        t0 = time.time()
        for i in range(0, N, 16):
            sl = slice(i, i + 16); x = X[sl].to(DEVICE); meta = META[sl].to(DEVICE); Mk = MASK[sl].to(DEVICE).float()
            B = x.size(0)
            with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                o = m(x, meta); z0 = o["logits"].float()
                res["z0"].append(z0.cpu())
                res["gate"].append(o["gate"][..., 1:].float().cpu() if "gate" in o else torch.zeros(B, C, 3))
                for p in PERTS:
                    d = []
                    for r in range(3):
                        mr = Mk[:, r:r + 1]
                        xp = _perturb(x.float(), mr, p, S)
                        d.append(z0 - m(xp, meta)["logits"].float())
                    res[f"D_{p}"].append(torch.stack(d, -1).cpu())
                dr, dm = [], []
                for r in range(3):
                    mr = torch.stack([torch.roll(Mk[b, r:r + 1], shifts=(int(shifts[i + b, r, 0]), int(shifts[i + b, r, 1])), dims=(1, 2)) for b in range(B)])
                    dr.append(z0 - m(_perturb(x.float(), mr, "blur33", S), meta)["logits"].float())
                    mm = MASK[other[i:i + B], r:r + 1].to(DEVICE).float()
                    dm.append(z0 - m(_perturb(x.float(), mm, "blur33", S), meta)["logits"].float())
                res["D_rand"].append(torch.stack(dr, -1).cpu()); res["D_mismatch"].append(torch.stack(dm, -1).cpu())
            # attribution baselines for the classes predicted positive (thresholds from validation)
            p0 = sig(z0.cpu().numpy() / T[None]); pos = p0 >= th[None]
            gcs, igs = torch.full((B, C, 3), float("nan")), torch.full((B, C, 3), float("nan"))
            for c in range(C):
                bi = np.where(pos[:, c])[0]
                if len(bi) == 0:
                    continue
                xb, mb, cls = x[bi].float(), meta[bi], torch.full((len(bi),), c, device=DEVICE, dtype=torch.long)
                gcs[bi, c] = _region_share(gradcam_maps(m, xb, mb, cls, S), Mk[bi]).cpu()
                igs[bi, c] = _region_share(ig_maps(m, xb, mb, cls), Mk[bi]).cpu()
            res["gc_share"].append(gcs); res["ig_share"].append(igs)
            if i % 160 == 0:
                print(name, i, "/", N, round((time.time() - t0) / 60, 1), "min", flush=True)
        res.pop("gradcam")
        arr = {k: torch.cat(v).numpy() for k, v in res.items()}
        np.savez_compressed(out / f"xai_{name}.npz", T=T, th=th, Y=ds.Y, M=ds.M, image_id=ds.image_ids, **arr)
        # quick summary (full analysis is redone offline from the npz)
        pz = sig(arr["z0"] / T[None]); pos = pz >= th[None]; rows = []
        srcs = {"gate": arr["gate"], "gradcam": arr["gc_share"], "ig": arr["ig_share"]}
        for sname, Sx in srcs.items():
            if name == "baseline" and sname == "gate":
                continue
            for dname in [f"D_{p}" for p in PERTS] + ["D_rand", "D_mismatch"]:
                g, d = Sx[pos], arr[dname][pos]; ok = ~np.isnan(g).any(1)
                g, d = g[ok], d[ok]
                rho = stats.spearmanr(g.ravel(), d.ravel())[0] if len(g) > 2 else np.nan
                rows.append({"model": name, "explanation": sname, "perturbation": dname[2:], "n_pairs": int(len(g)),
                             "spearman": rho, "top_region_agreement": float((g.argmax(1) == d.argmax(1)).mean()) if len(g) else np.nan,
                             "mean_drop": float(d.mean()) if len(d) else np.nan})
        pd.DataFrame(rows).to_csv(out / f"xai_summary_{name}.csv", index=False)
        print(pd.DataFrame(rows).round(3).to_string(), flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()

def analysis_bbox_asym(job):
    cfg, df, labels, R0, dsets, out, prev = _setup_analysis(job); S = cfg.IMG_SIZE; C = len(labels)
    nih_root = Path(find_root("auto", "Data_Entry_2017.csv"))
    bb = pd.read_csv(Path(find_root("auto", "BBox_List_2017.csv")) / "BBox_List_2017.csv").iloc[:, :6]
    bb.columns = ["image_id", "finding", "x", "y", "w", "h"]
    de = pd.read_csv(nih_root / "Data_Entry_2017.csv").rename(columns={"Image Index": "image_id"})
    paths = {os.path.basename(p): p for p in glob.glob(str(nih_root / "images*" / "images" / "*.png")) + glob.glob(str(nih_root / "images" / "*.png"))}
    MAP = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Effusion": "Pleural Effusion",
           "Nodule": "Nodule", "Infiltrate": "Lung Opacity", "Infiltration": "Lung Opacity"}
    bb["label"] = bb.finding.map(MAP); bb = bb[bb.label.notna()].copy()
    bb = bb.merge(de[["image_id", "Patient Age", "Patient Gender", "View Position"]], on="image_id")
    bb["path"] = bb.image_id.map(paths); bb = bb[bb.path.notna()].reset_index(drop=True)
    imgs = bb.drop_duplicates("image_id").reset_index(drop=True)
    Xl, WH = [], []
    for p in imgs.path:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE); WH.append(im.shape[::-1]); Xl.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA))
    X = torch.from_numpy(np.stack(Xl)).float().div(255)[:, None]; WH = np.array(WH, float)
    meta = torch.from_numpy(np.concatenate([(imgs["Patient Age"].clip(0, 100) / 100.0).values[:, None],
                       np.stack([(imgs["Patient Gender"] == "M"), (imgs["Patient Gender"] == "F")], 1),
                       np.stack([(imgs["View Position"] == "PA"), (imgs["View Position"] == "AP")], 1)], 1).astype(np.float32))
    ck = _ckpts(prev); res = {}
    for name in ["trace", "nocf"]:
        m = _load(*ck[name][:2], cfg, C, R0)
        for var, ab, flip in [("full", set(), False), ("no_asym", {"no_asym"}, False), ("full_hflip", set(), True)]:
            m.ab = ab; P, G, Z = [], [], []
            with torch.no_grad():
                for i in range(0, len(X), 32):
                    x = X[i:i + 32].to(DEVICE); x = torch.flip(x, dims=(3,)) if flip else x
                    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                        o = m(x, meta[i:i + 32].to(DEVICE))
                    Pm = F.interpolate(o["logP"].exp().float(), size=(S, S), mode="bilinear", align_corners=False)
                    if flip:
                        Pm = torch.flip(Pm, dims=(3,))
                    P.append(Pm.cpu().half()); G.append(o["gate"].float().cpu()); Z.append(o["logits"].float().cpu())
            res[f"{name}_{var}"] = {"P": torch.cat(P).numpy(), "g": torch.cat(G).numpy(), "z": torch.cat(Z).numpy()}
        m.ab = set(); del m; torch.cuda.empty_cache()
    np.savez_compressed(out / "bbox_asym_outputs.npz", image_id=imgs.image_id.values, WH=WH,
                        **{f"{n}_{k}": v for n, r in res.items() for k, v in r.items() if k != "P"})
    iid = {v: i for i, v in enumerate(imgs.image_id)}; REG = ["RL", "LL", "CM"]; rows = []
    for j, b in bb.iterrows():
        i = iid[b.image_id]; c = labels.index(b.label); sx, sy = S / WH[i, 0], S / WH[i, 1]
        x0, y0 = max(0, int(np.floor(b.x * sx))), max(0, int(np.floor(b.y * sy)))
        x1, y1 = min(S, max(int(np.ceil((b.x + b.w) * sx)), x0 + 1)), min(S, max(int(np.ceil((b.y + b.h) * sy)), y0 + 1))
        box = np.zeros((S, S), bool); box[y0:y1, x0:x1] = True; cx = (x0 + x1) / 2 / S
        r = {"row": j, "image_id": b.image_id, "label": b.label, "box_cx": cx, "box_side": "RL" if cx < 0.5 else "LL"}
        for n, o in res.items():
            P = o["P"][i].astype(np.float32); g = o["g"][i, c]
            r[f"{n}_box_region"] = REG[int(np.argmax([P[k][box].mean() for k in range(3)]))]
            r[f"{n}_top_region"] = REG[int(np.argmax(g[1:]))]
            r[f"{n}_gRL"], r[f"{n}_gLL"], r[f"{n}_gCM"], r[f"{n}_gG"] = g[1], g[2], g[3], g[0]
            Mc = sum(g[k + 1] * P[k] for k in range(3)); r[f"{n}_enrich"] = (Mc[box].sum() / Mc.sum()) / box.mean()
            yy, xx = np.unravel_index(np.argmax(Mc), Mc.shape)
            r[f"{n}_point_hit"] = bool(box[max(0, yy - 8):yy + 9, max(0, xx - 8):xx + 9].any())
            r[f"{n}_prob"] = float(sig(o["z"][i, c]))
        rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(out / "bbox_asym_rows.csv", index=False); summ = []
    for lab, g in list(D.groupby("label")) + [("ALL", D)]:
        s = {"label": lab, "n": len(g)}; lung = g[g.label != "Cardiomegaly"]
        for n in res:
            s[f"{n}_top_eq_box"] = (g[f"{n}_top_region"] == g[f"{n}_box_region"]).mean()
            s[f"{n}_laterality"] = ((lung[f"{n}_gRL"] > lung[f"{n}_gLL"]) == (lung.box_side == "RL")).mean() if len(lung) else np.nan
            s[f"{n}_enrich_median"] = g[f"{n}_enrich"].median(); s[f"{n}_point"] = g[f"{n}_point_hit"].mean()
            if len(lung) and lung.box_side.nunique() > 1:
                s[f"{n}_side_auc"] = roc_auc_score((lung.box_side == "RL").astype(int), lung[f"{n}_gRL"] - lung[f"{n}_gLL"])
        summ.append(s)
    SM = pd.DataFrame(summ); SM.to_csv(out / "bbox_asym_summary.csv", index=False); print(SM.round(3).T.to_string(), flush=True)

def _set_droppath(model, p, on):
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "DropPath":
            mod.drop_prob = p; mod.train(on); n += 1
    return n

TTA = [(0, 1, 0, 0, 1), (-5, 1, 0, 0, 1), (5, 1, 0, 0, 1), (0, 0.95, 0, 0, 1), (0, 1.05, 0, 0, 1),
       (0, 1, 0.03, 0, 1), (0, 1, -0.03, 0, 1), (0, 1, 0, 0.03, 1), (0, 1, 0, 0, 0.9), (0, 1, 0, 0, 1.1)]

def _tta(x, a, sc, tx, ty, gm):
    if (a, sc, tx, ty) != (0, 1, 0, 0):
        r = math.radians(a); cos, sin = math.cos(r) / sc, math.sin(r) / sc
        th = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], device=x.device, dtype=x.dtype)[None].expand(x.size(0), -1, -1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return x.clamp(1e-4, 1) ** gm if gm != 1 else x

@torch.no_grad()
def _stoch_logits(m, ds, cfg, mode, n):
    m.eval(); outs = []
    for x, y, mm, meta, _ in make_loader(ds, cfg, False):
        x, meta = x.to(DEVICE).float() / 255, meta.to(DEVICE); zs = []
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            if mode == "encoder_mc":
                _set_droppath(m, 0.1, True); m.set_mc(True)
                zs = [m(x, meta)["logits"].float() for _ in range(n)]
                _set_droppath(m, 0.1, False); m.set_mc(False)
            elif mode == "tta":
                zs = [m(_tta(x, *t), meta)["logits"].float() for t in TTA]
        outs.append(torch.stack(zs).cpu())
    return torch.cat(outs, 1).numpy().astype(np.float32)

def analysis_unc(job):
    cfg, df, labels, R0, dsets, out, prev = _setup_analysis(job); C = len(labels)
    ck = _ckpts(prev); cfg.DROP_PATH = 0.1      # creates DropPath modules (identity in eval); weights are unchanged
    for name in ["trace", "baseline"]:
        kind, ckp, _ = ck[name]; m = _load(kind, ckp, cfg, C, R0)
        print(name, "DropPath modules:", _set_droppath(m, 0.1, False), flush=True)
        arr = {}
        for split in ["val", "calib", "test"]:
            for mode, n in [("encoder_mc", 20), ("tta", len(TTA))]:
                arr[f"{split}_{mode}"] = _stoch_logits(m, dsets[split], cfg, mode, n)
                print(name, split, mode, arr[f"{split}_{mode}"].shape, flush=True)
            arr[f"{split}_Y"], arr[f"{split}_M"] = dsets[split].Y, dsets[split].M
        np.savez_compressed(out / f"unc_{name}.npz", **arr)
        del m; gc.collect(); torch.cuda.empty_cache()
    cfg.DROP_PATH = 0


def analysis_dup(job):
    """IU near-duplicate check: for every test image, highest similarity to any train/val/calib image
    (pixel correlation on 64x64 z-scored images and cosine of ImageNet ConvNeXt-T features)."""
    cfg = CFG; df, labels, R0, dsets = setup_data(cfg)
    out = Path(cfg.OUT) / "analysis_dup"; out.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(build_cache(df, cfg), dtype=np.uint8, mode="r", shape=(len(df), cfg.IMG_SIZE, cfg.IMG_SIZE))
    X = np.array(mm[df.cache_idx.values]).astype(np.float32)
    small = torch.nn.functional.interpolate(torch.from_numpy(X)[:, None], size=(64, 64), mode="area").flatten(1)
    small = (small - small.mean(1, keepdim=True)) / (small.std(1, keepdim=True) + 1e-6); small = small / small.norm(dim=1, keepdim=True)
    bb = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = torch.from_numpy(X[i:i + 64]).to(DEVICE)[:, None].div(255).expand(-1, 3, -1, -1)
            feats.append(bb((x - mean) / std).float().cpu())
    Fz = torch.cat(feats); Fz = Fz / Fz.norm(dim=1, keepdim=True)
    te = np.where(df.split.values == "test")[0]; ref = np.where(df.split.values != "test")[0]
    res = {}
    for nm, Z in [("pix", small), ("deep", Fz)]:
        S = Z[te] @ Z[ref].T; v, j = S.max(1)
        res[nm + "_max"] = v.numpy(); res[nm + "_nn"] = df.image_id.values[ref][j.numpy()]
        Sr = Z[ref[:2000]] @ Z[ref].T; Sr[torch.arange(2000), torch.arange(2000)] = -1   # within-reference nearest neighbour
        res[nm + "_ref_max"] = Sr.max(1).values.numpy()
    np.savez_compressed(out / "dup_scores.npz", test_image_id=df.image_id.values[te], **res)
    o = np.argsort(-res["deep_max"])[:24]
    fig, axs = plt.subplots(4, 12, figsize=(24, 8.5))
    for k, t in enumerate(o):
        a = te[t]; b = np.where(df.image_id.values == res["deep_nn"][t])[0][0]
        for r, ii in enumerate([a, b]):
            ax = axs[(k // 12) * 2 + r, k % 12]; ax.imshow(X[ii], cmap="gray"); ax.axis("off")
            ax.set_title(("test " if r == 0 else f"ref {df.split.values[ii]} ") + f"{res['deep_max'][t]:.3f}", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "dup_top_pairs.png", dpi=110); plt.close(fig)
    print("dup done", {k: np.percentile(v, [50, 90, 99]).round(4).tolist() for k, v in res.items() if k.endswith("max")}, flush=True)

ANALYSES = {"xai": analysis_xai, "bbox_asym": analysis_bbox_asym, "unc": analysis_unc, "dup": analysis_dup}


REG3 = ["RL", "LL", "CM"]
NONLAT = {"Cardiomegaly", "Aortic enlargement"}

@torch.no_grad()
def vindr_box_eval(model, cfg, ds, labels, out_dir):
    """Region and laterality tests against the VinDr radiologist boxes on the test images where the finding is positive
    (>= 2 of 3 radiologists). Unit = (image, finding); boxes of all radiologists who marked the finding are used."""
    model.eval(); S = cfg.IMG_SIZE; bx = VINDR_BOXES
    iid = {v: i for i, v in enumerate(ds.image_ids)}
    units = [(i, c) for i in range(len(ds)) for c in range(len(labels)) if ds.Y[i, c] == 1]
    imgs = sorted({i for i, _ in units})
    P, Gt, Z = {}, {}, {}
    for k in range(0, len(imgs), 32):
        b = imgs[k:k + 32]
        x = torch.stack([ds[i][0] for i in b]).float().div(255).to(DEVICE); meta = torch.from_numpy(ds.meta[b]).to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            o = model(x, meta)
        Pm = F.interpolate(o["logP"].exp().float(), size=(S, S), mode="bilinear", align_corners=False).cpu().numpy()
        for j, i in enumerate(b):
            P[i], Gt[i], Z[i] = Pm[j], o["gate"][j].float().cpu().numpy(), o["logits"][j].float().cpu().numpy()
    rows = []
    for i, c in units:
        lab = labels[c]; bb = bx[(bx.image_id == ds.image_ids[i]) & (bx.class_name == lab)]
        if len(bb) == 0:
            continue
        W, H = ds.orig_wh[i]; sx, sy = S / W, S / H
        box = np.zeros((S, S), bool); cxs = []
        for _, r in bb.iterrows():
            x0, y0 = max(0, int(np.floor(r.x_min * sx))), max(0, int(np.floor(r.y_min * sy)))
            x1, y1 = min(S, max(int(np.ceil(r.x_max * sx)), x0 + 1)), min(S, max(int(np.ceil(r.y_max * sy)), y0 + 1))
            box[y0:y1, x0:x1] = True; cxs.append((x0 + x1) / 2 / S)
        cxs = np.array(cxs); side = "RL" if (cxs < 0.5).all() else ("LL" if (cxs >= 0.5).all() else "both")
        p, g = P[i], Gt[i][c]
        Mc = sum(g[k + 1] * p[k] for k in range(3)); yy, xx = np.unravel_index(np.argmax(Mc), Mc.shape)
        rows.append({"image_id": ds.image_ids[i], "label": lab, "n_boxes": len(bb), "side": side,
                     "box_region": REG3[int(np.argmax([p[k][box].mean() for k in range(3)]))],
                     "top_region": REG3[int(np.argmax(g[1:]))], "gG": g[0], "gRL": g[1], "gLL": g[2], "gCM": g[3],
                     "enrich": float((Mc[box].sum() / Mc.sum()) / box.mean()),
                     "point_hit": bool(box[max(0, yy - 8):yy + 9, max(0, xx - 8):xx + 9].any()),
                     "box_frac": float(box.mean()), "prob": float(1 / (1 + np.exp(-Z[i][c])))})
    D = pd.DataFrame(rows); D.to_csv(Path(out_dir) / "vindr_box_rows.csv", index=False); summ = []
    for lab, g in list(D.groupby("label")) + [("ALL", D)]:
        lat = g[(~g.label.isin(NONLAT)) & (g.side != "both")]
        s = {"label": lab, "n_units": len(g), "n_lateral_units": len(lat),
             "top_eq_box_region": float((g.top_region == g.box_region).mean()),
             "point_hit": float(g.point_hit.mean()), "enrich_median": float(g.enrich.median()),
             "laterality_acc": float(((lat.gRL > lat.gLL) == (lat.side == "RL")).mean()) if len(lat) else np.nan,
             "side_auc": float(roc_auc_score((lat.side == "RL").astype(int), lat.gRL - lat.gLL)) if len(lat) and lat.side.nunique() > 1 else np.nan}
        summ.append(s)
    SM = pd.DataFrame(summ); SM.to_csv(Path(out_dir) / "vindr_box_summary.csv", index=False)
    print(SM.round(3).to_string(), flush=True)

def _noise_fill(x, Mk):
    g = torch.Generator(device=x.device); g.manual_seed(1)
    mu, sd = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True)
    return x * (1 - Mk) + (mu + sd * torch.randn(x.shape, generator=g, device=x.device)).clamp(0, 1) * Mk

def common_faithfulness(model, kind, cfg, ds, labels, T, th, out_dir):
    """Same protocol for every model: masks = the three fixed anatomical regions (default spatial prior, identical for all
    images and models); intervention effect = drop of the label logit under blur (training intervention), mean fill,
    Telea inpainting and noise fill; explanation = Grad-CAM share of each region (all models) and, for gated models, the
    gate weight. Saved per image and label; statistics are computed in analysis/mlj_rev2_faithfulness.py."""
    model.eval(); S = cfg.IMG_SIZE; C = len(labels)
    rng = np.random.RandomState(0); idx = rng.choice(len(ds), min(cfg.N_FAITH, len(ds)), replace=False)
    lp = default_prior(S, S, DEVICE).exp()[:3]; PRI = (lp / lp.amax((1, 2), keepdim=True)).float()
    res = defaultdict(list); t0 = time.time()
    for k in range(0, len(idx), 16):
        b = idx[k:k + 16]; B = len(b)
        x = torch.stack([ds[i][0] for i in b]).float().div(255).to(DEVICE); meta = torch.from_numpy(ds.meta[b]).to(DEVICE)
        with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            o = model(x, meta); z0 = o["logits"].float()
            res["z0"].append(z0.cpu())
            if "gate" in o:
                res["gate"].append(o["gate"].float().cpu())
            for how in ["blur33", "mean", "inpaint", "noise"]:
                d = []
                for r in range(3):
                    Mk = PRI[r][None, None].expand(B, -1, -1, -1)
                    xp = _noise_fill(x, Mk) if how == "noise" else _perturb(x, Mk, how, S)
                    d.append(z0 - model(xp, meta)["logits"].float())
                res[f"D_{how}"].append(torch.stack(d, -1).cpu())
        gcs = torch.zeros(B, C, 3)
        for c in range(C):
            cls = torch.full((B,), c, device=DEVICE, dtype=torch.long)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                cam = gradcam_maps(model, x, meta, cls, S).float()
            gcs[:, c] = _region_share(cam, PRI[None].expand(B, -1, -1, -1)).cpu()
        res["gc_share"].append(gcs)
    arr = {kk: torch.cat(v).numpy() for kk, v in res.items()}
    np.savez_compressed(Path(out_dir) / "common_faithfulness.npz", idx=idx, T=T, th=th, Y=ds.Y[idx], M=ds.M[idx],
                        image_id=ds.image_ids[idx], **arr)
    print("common faithfulness", kind, round((time.time() - t0) / 60, 1), "min", flush=True)

def vindr_gate_response(model, cfg, ds, labels, out_dir):
    """Lesion-removal test: for each test image with a lateral VinDr finding (all boxes in one lung), remove the boxed
    evidence (Telea inpainting of the union of the radiologists' boxes) and, as sham, the mirror-image box in the other
    lung; record the label's gate weights and logits before and after."""
    model.eval(); S = cfg.IMG_SIZE; bx = VINDR_BOXES; rows = []
    units = [(i, c) for i in range(len(ds)) for c in range(len(labels)) if ds.Y[i, c] == 1 and labels[c] not in NONLAT]
    for i, c in units:
        lab = labels[c]; bb = bx[(bx.image_id == ds.image_ids[i]) & (bx.class_name == lab)]
        if len(bb) == 0:
            continue
        W, H = ds.orig_wh[i]; sx, sy = S / W, S / H
        box = np.zeros((S, S), np.float32); cxs = []
        for _, r in bb.iterrows():
            x0, y0 = max(0, int(np.floor(r.x_min * sx))), max(0, int(np.floor(r.y_min * sy)))
            x1, y1 = min(S, max(int(np.ceil(r.x_max * sx)), x0 + 1)), min(S, max(int(np.ceil(r.y_max * sy)), y0 + 1))
            box[y0:y1, x0:x1] = 1; cxs.append((x0 + x1) / 2 / S)
        cxs = np.array(cxs)
        if not ((cxs < 0.5).all() or (cxs >= 0.5).all()) or box.mean() > 0.25:
            continue
        side = "RL" if (cxs < 0.5).all() else "LL"
        mir = box[:, ::-1].copy()
        if (mir * box).sum() > 0.1 * box.sum():
            continue
        x = ds[i][0][None].float().div(255).to(DEVICE); meta = torch.from_numpy(ds.meta[[i]]).to(DEVICE)
        Mb = torch.from_numpy(np.stack([box, mir]))[:, None].to(DEVICE)
        xx = torch.cat([x, _inpaint(x.expand(2, -1, -1, -1).contiguous(), Mb)])
        with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            o = model(xx, meta.expand(3, -1))
        g = o["gate"][:, c].float().cpu().numpy(); z = o["logits"][:, c].float().cpu().numpy()
        les = 1 if side == "RL" else 2; oth = 3 - les
        rows.append({"image_id": ds.image_ids[i], "label": lab, "side": side, "box_frac": float(box.mean()),
                     "g_les_0": g[0, les], "g_les_rm": g[1, les], "g_les_sham": g[2, les],
                     "g_oth_0": g[0, oth], "g_oth_rm": g[1, oth], "g_oth_sham": g[2, oth],
                     "z0": z[0], "z_rm": z[1], "z_sham": z[2]})
    D = pd.DataFrame(rows); D.to_csv(Path(out_dir) / "vindr_gate_response.csv", index=False)
    if len(D):
        print("gate response: n", len(D), "mean drop in lesion-side gate removal", round((D.g_les_0 - D.g_les_rm).mean(), 4),
              "sham", round((D.g_les_0 - D.g_les_sham).mean(), 4), "logit drop", round((D.z0 - D.z_rm).mean(), 3),
              "sham", round((D.z0 - D.z_sham).mean(), 3), flush=True)

def _r3_dir():
    for d, dirs, files in os.walk(os.environ.get("KAGGLE_INPUT", "/kaggle/input"), followlinks=True):
        if Path(d, "r3_trace_seed42", "trace_best.pt").exists():
            return Path(d)
    raise FileNotFoundError("revision-3 checkpoints (r3_trace_seed42/trace_best.pt) not found:\n" + list_inputs())

def analysis_xai_seeds(job):
    """IU-CXR: perturbation family, Grad-CAM / IG and controls for every retrained seed (TRACE-MoE and w/o CF)."""
    cfg = CFG; cfg.BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"; cfg.PRETRAINED = False; cfg.ABLATE = []; cfg.DROP_PATH = 0
    df, labels, R0, dsets = setup_data(cfg); S = cfg.IMG_SIZE; C = len(labels)
    out = Path(cfg.OUT) / "analysis_xai_seeds"; out.mkdir(parents=True, exist_ok=True)
    prev = _r3_dir(); ds = dsets["test"]; N = len(ds)
    X, META = _test_tensor(ds)
    rng = np.random.RandomState(0); other = rng.permutation(N); shifts = rng.randint(S // 5, S - S // 5, size=(N, 3, 2))
    # cost of the three model types on this GPU (untrained weights; latency and memory do not depend on the weights)
    for kind in ["baseline", "trace"]:
        mm_ = {"trace": TRACEMoE}.get(kind, BaselineNet)(cfg, C, R0).to(DEVICE)
        measure_cost(mm_, ds, cfg, out / f"cost_{kind}.json", None, None); del mm_; torch.cuda.empty_cache()
    for seed in job.get("seeds", [42, 7, 123, 2024, 31337]):
        mt = _load("trace", prev / f"r3_trace_seed{seed}" / "trace_best.pt", cfg, C, R0)
        masks, lowres = [], []
        with torch.no_grad():
            for i in range(0, N, 32):
                x = X[i:i + 32].to(DEVICE); me = META[i:i + 32].to(DEVICE)
                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                    Pm = mt(x, me)["logP"].exp().float()
                lowres.append(Pm[:, :3].flatten(1).cpu())
                Mk = F.interpolate(Pm, size=(S, S), mode="bilinear", align_corners=False)[:, :3]
                masks.append((Mk / Mk.amax((2, 3), keepdim=True).clamp_min(1e-6)).cpu().half())
        MASK = torch.cat(masks); LR = torch.cat(lowres)
        dist = torch.cdist(LR, LR); dist.fill_diagonal_(float("inf")); donor = dist.argmin(1).numpy()
        lp = anatomical_log_prior(8, 8, DEVICE).exp().float()
        PRI = F.interpolate(lp[None, :3], size=(S, S), mode="bilinear", align_corners=False)[0]
        PRI = (PRI / PRI.amax((1, 2), keepdim=True)).cpu()
        del mt; torch.cuda.empty_cache()
        for name, tag in [("trace", "r3_trace"), ("nocf", "r3_nocf")]:
            m = _load("trace", prev / f"{tag}_seed{seed}" / "trace_best.pt", cfg, C, R0)
            pz = np.load(prev / f"{tag}_seed{seed}" / "trace" / "test_predictions.npz", allow_pickle=True); T, th = pz["T"], pz["th"]
            res = defaultdict(list); t0 = time.time()
            for i in range(0, N, 16):
                sl = slice(i, i + 16); x = X[sl].to(DEVICE); meta = META[sl].to(DEVICE); Mk = MASK[sl].to(DEVICE).float(); B = x.size(0)
                with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                    o = m(x, meta); z0 = o["logits"].float()
                    res["z0"].append(z0.cpu()); res["gate"].append(o["gate"][..., 1:].float().cpu())
                    for p in PERTS:
                        res[f"D_{p}"].append(torch.stack([z0 - m(_perturb(x.float(), Mk[:, r:r + 1], p, S), meta)["logits"].float()
                                                          for r in range(3)], -1).cpu())
                    dr, dm, dp, dd = [], [], [], []
                    for r in range(3):
                        mr = torch.stack([torch.roll(Mk[b, r:r + 1], shifts=(int(shifts[i + b, r, 0]), int(shifts[i + b, r, 1])), dims=(1, 2)) for b in range(B)])
                        dr.append(z0 - m(_perturb(x.float(), mr, "blur33", S), meta)["logits"].float())
                        dm.append(z0 - m(_perturb(x.float(), MASK[other[i:i + B], r:r + 1].to(DEVICE).float(), "blur33", S), meta)["logits"].float())
                        dd.append(z0 - m(_perturb(x.float(), MASK[donor[i:i + B], r:r + 1].to(DEVICE).float(), "blur33", S), meta)["logits"].float())
                        dp.append(z0 - m(_perturb(x.float(), PRI[r:r + 1][None].expand(B, -1, -1, -1).to(DEVICE), "blur33", S), meta)["logits"].float())
                    for k_, v_ in [("D_rand", dr), ("D_mismatch", dm), ("D_donor", dd), ("D_prior", dp)]:
                        res[k_].append(torch.stack(v_, -1).cpu())
                p0 = 1 / (1 + np.exp(-z0.cpu().numpy() / T[None])); pos = p0 >= th[None]
                gcs, igs = torch.full((B, C, 3), float("nan")), torch.full((B, C, 3), float("nan"))
                for c in range(C):
                    bi = np.where(pos[:, c])[0]
                    if len(bi) == 0:
                        continue
                    xb, mb, cls = x[bi].float(), meta[bi], torch.full((len(bi),), c, device=DEVICE, dtype=torch.long)
                    gcs[bi, c] = _region_share(gradcam_maps(m, xb, mb, cls, S), Mk[bi]).cpu()
                    igs[bi, c] = _region_share(ig_maps(m, xb, mb, cls), Mk[bi]).cpu()
                res["gc_share"].append(gcs); res["ig_share"].append(igs)
            arr = {k: torch.cat(v).numpy() for k, v in res.items()}
            np.savez_compressed(out / f"xai_{name}_seed{seed}.npz", T=T, th=th, Y=ds.Y, M=ds.M, image_id=ds.image_ids,
                                donor=donor, other=other, **arr)
            print("xai seed", seed, name, round((time.time() - t0) / 60, 1), "min", flush=True)
            del m; gc.collect(); torch.cuda.empty_cache()

ANALYSES["xai_seeds"] = analysis_xai_seeds
# ===================== Multi-seed / multi-baseline runner (added for the AIIM revision) =====================
import subprocess, sys, shutil
PILOT_DEFAULT = "0"
PILOT = os.environ.get("PILOT", PILOT_DEFAULT) == "1"
QDIR = "/kaggle/working/queue"
if PILOT:
    CFG.EPOCHS, CFG.N_BOOT, CFG.EXTERNAL_MAX, CFG.CF_START_EPOCH, CFG.MC_SAMPLES = 1, 50, 300, 0, 5
CFG.OUT = f"/kaggle/working/trace_moe_{CFG.DATASET}"

def _phash(img):
    d = cv2.dct(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].flatten()[1:]
    bits = d > np.median(d)
    return int("".join("1" if b else "0" for b in bits), 2)

_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)

def _dicom_meta():
    """Sex and age from the DICOM headers of the VinDr-CXR Kaggle release (CC0 header extraction, dataset
    sunhwan/vinbigdata-chest-xray-dicom-metadata). The headers carry no patient or study identifier."""
    for d, dirs, files in os.walk(os.environ.get("KAGGLE_INPUT", "/kaggle/input"), followlinks=True):
        if "images.csv" in files:
            m = pd.read_csv(Path(d, "images.csv"))
            if "fname" in m and "PatientSex" in m:
                m["image_id"] = m.fname.map(lambda s: Path(s).stem)
                m["age"] = pd.to_numeric(m.PatientAge.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
                return m.set_index("image_id")[["PatientSex", "age", "PatientAge"]]
    return None

def near_duplicate_pairs(df, cfg, tag, k=5):
    """Perceptual hash (63-bit DCT hash) and ImageNet ConvNeXt-T features (cosine) for every image; returns for each
    image its k nearest neighbours by cosine plus every pair with Hamming distance <= 10."""
    cache = build_cache(df, cfg); N, S = len(df), cfg.IMG_SIZE
    mm = np.memmap(cache, dtype=np.uint8, mode="r", shape=(N, S, S))
    H = np.array([_phash(np.array(mm[i])) for i in range(N)], dtype=np.uint64)
    fm = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=not SMOKE, num_classes=0).to(DEVICE).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, N, 128):
            x = torch.from_numpy(np.array(mm[i:i + 128])).to(DEVICE).float().div(255)[:, None]
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                feats.append(F.normalize(fm((x - mean) / std).float(), dim=1))
    Fe = torch.cat(feats); del fm; torch.cuda.empty_cache()
    rows = []
    Hb8 = H.view(np.uint8).reshape(N, 8)
    for i in range(0, N, 512):
        cs = Fe[i:i + 512] @ Fe.T
        for j in range(cs.size(0)):
            cs[j, i + j] = -1
        top = cs.topk(k, 1); tv, ti = top.values.cpu().numpy(), top.indices.cpu().numpy()
        ham = _POP[np.bitwise_xor(Hb8[i:i + 512, None, :], Hb8[None, :, :])].sum(-1)
        for j in range(cs.size(0)):
            a = i + j
            cand = set(ti[j].tolist()) | set(np.where(ham[j] <= 10)[0].tolist())
            cand.discard(a)
            for b in cand:
                rows.append((min(a, b), max(a, b), float(cs[j, b]), int(ham[j, b])))
    Pd = pd.DataFrame(rows, columns=["i", "j", "cos", "ham"]).drop_duplicates(["i", "j"]).reset_index(drop=True)
    Pd["id_i"], Pd["id_j"] = df.image_id.values[Pd.i], df.image_id.values[Pd.j]
    Pd.to_csv(Path(cfg.OUT) / f"{tag}_near_duplicate_candidates.csv", index=False)
    return Pd

def group_near_duplicates(df, cfg):
    """Group possibly related VinDr images (connected components of near-duplicate links) so that a group is never split
    across train / val / calib / test. Link: cosine >= t_cos or Hamming <= t_ham, unless the DICOM sex tags disagree (M/F)
    or the ages differ by more than 10 years. Thresholds are tightened until no group exceeds 1% of the images."""
    out = Path(cfg.OUT); f = out / "vindr_groups.csv"
    if f.exists():
        g = pd.read_csv(f).set_index("image_id").group
        df["pid"] = df.image_id.map(g).astype(str); return df
    Pd = near_duplicate_pairs(df, cfg, "vindr")
    meta = _dicom_meta(); ids = df.image_id.values
    if meta is not None:
        sx = meta.PatientSex.reindex(ids).values; ag = meta.age.reindex(ids).values
        bad_sex = np.isin(sx[Pd.i], ["M", "F"]) & np.isin(sx[Pd.j], ["M", "F"]) & (sx[Pd.i] != sx[Pd.j])
        bad_age = np.abs(ag[Pd.i] - ag[Pd.j]) > 10
        Pd["meta_inconsistent"] = bad_sex | np.nan_to_num(bad_age, nan=0).astype(bool)
    else:
        Pd["meta_inconsistent"] = False
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = len(df); limit = max(10, N // 100)
    def comps(L):
        A = coo_matrix((np.ones(len(L)), (L.i, L.j)), shape=(N, N))
        nc, lab = connected_components(A, directed=False); return nc, lab, np.bincount(lab).max()
    t_ham = 10                         # hash threshold first (hash links alone), then the cosine threshold
    while t_ham > 0 and comps(Pd[(Pd.ham <= t_ham) & ~Pd.meta_inconsistent])[2] > limit:
        t_ham -= 1
    t_cos = 0.95
    while True:
        L = Pd[((Pd.cos >= t_cos) | (Pd.ham <= t_ham)) & ~Pd.meta_inconsistent]
        nc, lab, big = comps(L)
        if big <= limit or t_cos >= 0.999:
            break
        t_cos = round(t_cos + 0.005, 4)
    sizes = np.bincount(lab)
    rep_ = {"n_images": int(N), "n_candidate_pairs": int(len(Pd)), "t_cos": t_cos, "t_ham": t_ham,
            "n_links": int(len(L)), "n_groups": int(nc), "n_images_in_multi_groups": int((sizes[lab] > 1).sum()),
            "largest_group": int(big), "group_size_counts": {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
            "links_blocked_by_metadata": int((((Pd.cos >= t_cos) | (Pd.ham <= t_ham)) & Pd.meta_inconsistent).sum()),
            "dicom_meta_found": meta is not None,
            "cos_quantiles_nn": {str(q): float(Pd.groupby("i").cos.max().quantile(q)) for q in [0.5, 0.9, 0.99, 0.999]},
            "ham_quantiles_nn": {str(q): float(Pd.groupby("i").ham.min().quantile(q)) for q in [0.001, 0.01, 0.1, 0.5]}}
    json.dump(rep_, open(out / "vindr_grouping_report.json", "w"), indent=1); print("grouping", json.dumps(rep_), flush=True)
    # montage of the most similar linked pairs and of pairs just below the threshold, for visual checking
    try:
        cache = build_cache(df, cfg); mm = np.memmap(cache, dtype=np.uint8, mode="r", shape=(N, cfg.IMG_SIZE, cfg.IMG_SIZE))
        sel = pd.concat([L.sort_values("cos", ascending=False).head(12), L.sort_values("cos").head(12),
                         Pd[~Pd.index.isin(L.index)].sort_values("cos", ascending=False).head(12)])
        fig, ax = plt.subplots(6, 12, figsize=(24, 12))
        for n, (_, r) in enumerate(sel.iterrows()):
            a = ax[(n // 12) * 2, n % 12], ax[(n // 12) * 2 + 1, n % 12]
            a[0].imshow(mm[int(r.i)], cmap="gray"); a[1].imshow(mm[int(r.j)], cmap="gray")
            a[0].set_title(f"cos {r.cos:.3f} h {int(r.ham)}", fontsize=7)
        for a in ax.ravel():
            a.axis("off")
        fig.savefig(out / "vindr_near_duplicate_montage.png", dpi=80, bbox_inches="tight"); plt.close(fig)
    except Exception as e:
        print("montage failed", e)
    pd.DataFrame({"image_id": ids, "group": [f"g{v}" for v in lab]}).to_csv(f, index=False)
    df["pid"] = [f"g{v}" for v in lab]
    return df

def setup_data(cfg):
    if cfg.DATASET == "vindr":
        df, labels = build_vindr()
        if cfg.GROUP_DUPS:
            df = group_near_duplicates(df, cfg)
    else:
        cfg.IU_ROOT = find_root(cfg.IU_ROOT, "indiana_reports.csv")
        df, labels = build_iu(cfg.IU_ROOT)
    R0 = relevance_prior(labels)
    df = patient_split(df, cfg)
    cache = build_cache(df, cfg) if cfg.USE_CACHE else None
    if cache:
        df["cache_idx"] = np.arange(len(df))
    dsets = {s: CXRDataset(df[df.split == s].reset_index(drop=True), labels, cfg.IMG_SIZE, cache, len(df))
             for s in ["train", "val", "calib", "test"]}
    return df, labels, R0, dsets

def prep():
    os.makedirs(CFG.OUT, exist_ok=True)
    df, labels, R0, dsets = setup_data(CFG)
    df.drop(columns=["path"]).to_csv(Path(CFG.OUT) / "split_manifest.csv", index=False)
    info = {"labels": labels, "split_sizes": df.split.value_counts().to_dict(), "n_reports": int(df.pid.nunique()),
            "positives": {l: {s: int(df.loc[df.split == s, l].sum()) for s in ["train", "val", "calib", "test"]} for l in labels},
            "R0": R0.numpy().round(3).tolist()}
    e, name = load_external(CFG, labels) if CFG.EXTERNAL else (None, None)
    if e is not None:
        build_cache(e, CFG)
        info["external"] = {"name": name, "n": int(len(e)), "patients": int(e.pid.nunique()),
                            "positives": {l: int((e[l] == 1).sum()) for l in labels if (e[l] >= 0).any()}}
    json.dump(info, open(Path(CFG.OUT) / "data_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1))
    if CFG.DATASET == "iu":
        try:
            Pd = near_duplicate_pairs(df.reset_index(drop=True), CFG, "iu")
            sp = df.split.values; Pd["split_i"], Pd["split_j"] = sp[Pd.i], sp[Pd.j]
            Pd["pid_i"], Pd["pid_j"] = df.pid.values[Pd.i], df.pid.values[Pd.j]
            Pd.to_csv(Path(CFG.OUT) / "iu_near_duplicate_candidates.csv", index=False)
        except Exception as e:
            print("IU near-duplicate scan failed", e)

@torch.no_grad()
def measure_cost(model, ds, cfg, out_json, train_peak_mb, train_sec_per_epoch):
    """Inference latency (batch 1 and evaluation batch) and peak GPU memory on the current device."""
    model.eval(); res = {"device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
                         "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                         "train_peak_mem_MB": train_peak_mb, "train_sec_per_epoch": train_sec_per_epoch}
    x, y, m, meta, _ = next(iter(make_loader(ds, cfg, False)))
    x, meta = x.to(DEVICE).float() / 255, meta.to(DEVICE)
    for B in [1, x.size(0)]:
        xb, mb = x[:B], meta[:B]
        for _ in range(5):
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                model(xb, mb)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); n = 30 if B == 1 else 10
        for _ in range(n):
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                model(xb, mb)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        res[f"latency_ms_batch{B}"] = (time.time() - t0) / n * 1000
        res[f"latency_ms_per_image_batch{B}"] = res[f"latency_ms_batch{B}"] / B
        res[f"infer_peak_mem_MB_batch{B}"] = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            model(x[:1].float(), meta[:1])
        res["GFLOPs_forward_per_image"] = fc.get_total_flops() / 1e9 / 2   # multiply-accumulates counted once
        res["GFLOPs_note"] = "torch.utils.flop_counter total / 2 (MACs), single forward pass, fp32, 256x256"
    except Exception as e:
        res["GFLOPs_forward_per_image"] = None; print("flop counter failed", e)
    # deployed pipeline: one encoder pass + cfg.MC_SAMPLES stochastic passes of the heads (dropout on), as in evaluation
    for B in [1, x.size(0)]:
        xb, mb = x[:B], meta[:B]
        def pipe():
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                f, _ = model.encode(xb); model.heads(f, mb); model.set_mc(True)
                for _ in range(cfg.MC_SAMPLES):
                    model.heads(f, mb)
                model.set_mc(False)
        for _ in range(3):
            pipe()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time(); n = 20 if B == 1 else 5
        for _ in range(n):
            pipe()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        res[f"pipeline_mc{cfg.MC_SAMPLES}_ms_batch{B}"] = (time.time() - t0) / n * 1000
        res[f"pipeline_mc{cfg.MC_SAMPLES}_images_per_s_batch{B}"] = B / ((time.time() - t0) / n)
    json.dump(res, open(out_json, "w"), indent=1); print("cost", json.dumps(res), flush=True)
    return res

def run_job(job):
    cfg = CFG
    cfg.ABLATE = job.get("ablate", [])
    if job["tag"] in ANALYSES:
        return ANALYSES[job["tag"]](job)
    cfg.PRETRAINED, cfg.DROP_PATH = not SMOKE, 0
    cfg.BACKBONE = {"densenet": "densenet121.tv_in1k", "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k"}.get(
        job.get("backbone"), "convnext_tiny.fb_in22k_ft_in1k")
    cfg.SPATIAL, cfg.PRIOR_VARIANT = job.get("spatial", "default"), job.get("prior", "default")
    cfg.RRR_LAMBDA = float(job.get("rrr_lambda", 1.0))
    cfg.EXTERNAL = job.get("external_set", cfg.EXTERNAL) if job.get("external") else cfg.EXTERNAL
    df, labels, R0, dsets = setup_data(cfg)
    seed = job["seed"]; run_dir = Path(cfg.OUT) / f"{job['tag']}_seed{seed}"; run_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"job": job, **{k: v for k, v in vars(cfg).items() if not k.startswith("_")}},
              open(run_dir / "config.json", "w"), indent=1, default=str)
    base_P = None; t0 = time.time()
    for kind in job["kinds"]:
        cfg.ABLATE = job.get("ablate", []) if kind == "trace" else []
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        m = train_model(kind, cfg, dsets["train"], dsets["val"], len(labels), R0, seed, run_dir)
        _peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None
        _h = pd.read_csv(run_dir / f"{kind}_history.csv")
        measure_cost(m, dsets["test"], cfg, run_dir / f"{kind}_cost.json", _peak, float(_h.sec.mean()))
        s, P, T, cp = evaluate(kind, m, cfg, dsets, labels, R0, run_dir, baseline_test=base_P if kind == "trace" else None)
        if kind == "baseline":
            base_P = P
        if cfg.DATASET == "vindr" and kind == "trace":
            vindr_box_eval(m, cfg, dsets["test"], labels, run_dir / kind)
            vindr_gate_response(m, cfg, dsets["test"], labels, run_dir / kind)
        try:
            common_faithfulness(m, kind, cfg, dsets["test"], labels, T, np.load(run_dir / kind / "test_predictions.npz")["th"], run_dir / kind)
        except Exception as e:
            import traceback; traceback.print_exc()
        if job.get("external"):
            external_eval(m, cfg, labels, T, cp, run_dir / kind)
            if job.get("null_meta") and kind == "trace":
                external_eval(m, cfg, labels, T, cp, run_dir / kind, null_meta=True)
        if not job.get("keep_ckpt"):
            (run_dir / f"{kind}_best.pt").unlink(missing_ok=True)
        del m; gc.collect(); torch.cuda.empty_cache()
    json.dump({"minutes": (time.time() - t0) / 60}, open(run_dir / "time.json", "w"))
    print("DONE", job["tag"], seed, round((time.time() - t0) / 60, 1), "min", flush=True)

def worker(wid):
    deadline = float(os.environ.get("TRACE_DEADLINE", "1e18"))
    while True:
        if time.time() > deadline:
            print("deadline reached, not claiming more jobs", flush=True); return
        jobs = sorted(f for f in os.listdir(QDIR) if f.endswith(".json"))
        if not jobs:
            return
        src = f"{QDIR}/{jobs[0]}"; dst = src + f".claimed{wid}"
        try:
            os.rename(src, dst)
        except OSError:
            continue
        job = json.load(open(dst))
        try:
            r = subprocess.run([sys.executable, "/kaggle/working/trace_run.py", "job", dst],
                               env=dict(os.environ, TRACE_DATASET=job.get("dataset", "iu")))
            if r.returncode != 0:
                raise RuntimeError(f"job exit {r.returncode}")
            os.rename(dst, dst.replace(".claimed", ".done"))
        except Exception:
            import traceback; tb = traceback.format_exc(); print(tb, flush=True)
            os.makedirs("/kaggle/working/failed", exist_ok=True)
            open(f"/kaggle/working/failed/FAILED_{job.get('dataset', 'iu')}_{job['tag']}_s{job.get('seed', 0)}.txt", "w").write(tb)
        gc.collect(); torch.cuda.empty_cache()

def report():
    rows = []
    for f in sorted(glob.glob(f"{CFG.OUT}/*_seed*/*/summary.json")):
        s = json.load(open(f)); run = Path(f).parent.parent.name; kind = Path(f).parent.name
        r = {"run": run, "kind": kind, "AUROC": s.get("macro_AUROC"), "F1": s.get("macro_F1"), "AUPRC": s.get("macro_AUPRC"),
             "ECE": s.get("calibration_scaled", {}).get("ECE"), "AURC_msp": s.get("AURC_MSP"), "AURC_ev": s.get("AURC_evidence")}
        for cpn in ["standard_mondrian_CP", "evidence_adaptive_CP"]:
            if cpn in s:
                r[cpn[:4] + "_cov"] = s[cpn]["macro_coverage_pos"]; r[cpn[:4] + "_pred"] = s[cpn]["predict_rate"]
        if "faithfulness" in s:
            r["rho"] = s["faithfulness"]["spearman_gate_vs_logit_drop"]; r["top"] = s["faithfulness"]["top_region_agreement"]
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(f"{CFG.OUT}/all_runs_summary.csv", index=False)
    pd.set_option("display.width", 250); print(R.round(4).to_string())
    for f in sorted(glob.glob(f"{CFG.OUT}/*_seed*/*/external_*.csv")):
        if f.endswith("_conformal.csv"):
            continue
        e = pd.read_csv(f); print(f, "macro AUROC", round(e.AUROC.mean(), 4))
    print("FAILED:", glob.glob(f"{CFG.OUT}/FAILED_*"))

def driver():
    me = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] and os.path.exists(sys.argv[0]) else None
    if me is None or not me.endswith(".py"):
        me = globals().get("__file__")
    print("script path:", me, flush=True)
    shutil.copy(me, "/kaggle/working/trace_run.py")
    env = dict(os.environ, PILOT="1" if PILOT else "0", TRACE_DEADLINE=str(time.time() + 10.0 * 3600))
    t0 = time.time(); print("GPUs:", torch.cuda.device_count(), "| pilot:", PILOT, flush=True)
    RUN_SET = os.environ.get("RUN_SET", "A")
    if RUN_SET == "B":
        env["TRACE_EXTERNAL"] = "vindr"
    env["TRACE_DEADLINE"] = str(time.time() + float(os.environ.get("CLAIM_HOURS", "8.5")) * 3600)
    for dset in (["vindr"] if RUN_SET in ("A", "E") else ["iu"]):
        if RUN_SET == "C":
            CFG.EXTERNAL = None
        r = subprocess.run([sys.executable, "/kaggle/working/trace_run.py", "prep"], capture_output=True, text=True,
                           env=dict(env, TRACE_DATASET=dset))
        print(dset, r.stdout[-6000:], r.stderr[-3000:], "prep min", round((time.time() - t0) / 60, 1), flush=True)
    os.makedirs(QDIR, exist_ok=True)
    P = lambda s: {"tag": "pair", "kinds": ["baseline", "trace"], "seed": s, "external": True, "keep_ckpt": False}
    N = lambda s: {"tag": "trace_nocf", "kinds": ["trace"], "ablate": ["no_cf"], "seed": s, "external": True, "keep_ckpt": False}
    D = lambda s: {"tag": "densenet", "kinds": ["baseline"], "backbone": "densenet", "seed": s, "external": True}
    M = lambda s: {"tag": "plain_moe", "kinds": ["plain_moe"], "seed": s, "external": True}
    V = lambda s: {"tag": "vit", "kinds": ["baseline"], "backbone": "vit", "seed": s, "external": True}
    T3 = lambda s: {"tag": "r3_trace", "kinds": ["trace"], "seed": s, "external": True, "null_meta": True, "keep_ckpt": True}
    N3 = lambda s: {"tag": "r3_nocf", "kinds": ["trace"], "ablate": ["no_cf"], "seed": s, "external": True, "null_meta": True, "keep_ckpt": True}
    VP = lambda s: {"dataset": "vindr", "tag": "vindr_pair", "kinds": ["baseline", "trace"], "seed": s, "ablate": ["no_meta"]}
    VN = lambda s: {"dataset": "vindr", "tag": "vindr_nocf", "kinds": ["trace"], "ablate": ["no_cf", "no_meta"], "seed": s}
    VP = lambda s: {"dataset": "vindr", "tag": "vindr_pair", "kinds": ["baseline", "trace"], "seed": s, "ablate": ["no_meta"], "keep_ckpt": True}
    VC = lambda tag, s, **k: {"dataset": "vindr", "tag": f"vindr_{tag}", "seed": s, **k}
    IC = lambda tag, s, **k: {"dataset": "iu", "tag": f"iu_{tag}", "seed": s, **k}
    comp = lambda mk, s: [mk("rrr", s, kinds=["rrr"]),
                          mk("gatesup", s, kinds=["trace"], ablate=["no_cf", "no_meta", "gatesup"]),
                          mk("routeent", s, kinds=["trace"], ablate=["no_cf", "no_meta", "routeent"])]
    if RUN_SET == "A":     # VinDr-CXR, grouped split: 5 seeds of the main comparison + comparators (3 seeds)
        plan = []
        for s in [42, 7, 123]:
            plan += [VP(s)] + comp(VC, s) + [VN(s), VC("densenet", s, kinds=["baseline"], backbone="densenet"),
                     VC("vit", s, kinds=["baseline"], backbone="vit"), VC("plain_moe", s, kinds=["plain_moe"])]
        plan += [VP(2024), VN(2024), VP(31337), VN(31337)]
    elif RUN_SET == "E":   # VinDr-CXR: missing pair seed + RRR (scale-invariant penalty) weight sweep, 3 seeds
        plan = [VP(31337)]
        for lam in [0.1, 0.01, 0.001]:
            plan += [VC(f"rrr2_l{lam}", s, kinds=["rrr"], rrr_lambda=lam) for s in [42, 7, 123]]
    elif RUN_SET == "F":   # IU-CXR: RRR (scale-invariant penalty) weight sweep, 3 seeds
        plan = []
        for lam in [1.0, 0.1, 0.01, 0.001]:
            plan += [IC(f"rrr2_l{lam}", s, kinds=["rrr"], rrr_lambda=lam) for s in [42, 7, 123]]
    elif RUN_SET == "D":   # IU-CXR: RRR with the float32 gradient penalty
        plan = [IC("rrr_fp32", s, kinds=["rrr"]) for s in [42, 7, 123]]
    elif RUN_SET == "C":   # IU-CXR: RRR weight chosen on validation (0.1, 0.01) and the third seed of three variants
        plan = [IC("spatial_shift", 123, kinds=["trace"], spatial="shift"), IC("spatial_uniform", 123, kinds=["trace"], spatial="uniform"),
                IC("fixed_partition", 123, kinds=["trace"], ablate=["no_anat"])]
        for lam, tg in [(0.1, "rrr_l0.1"), (0.01, "rrr_l0.01")]:
            plan += [IC(tg, s, kinds=["rrr"], rrr_lambda=lam) for s in [42, 7, 123]]
    else:                  # IU-CXR: comparators, prior variants, fixed partition, external VinDr (3 seeds)
        plan = []
        for s in [42, 7, 123]:
            plan += [IC("pair_extvindr", s, kinds=["baseline", "trace"], external=True, external_set="vindr")] + comp(IC, s)
            plan += [IC("prior_random", s, kinds=["trace"], prior="random"), IC("prior_uniform", s, kinds=["trace"], prior="uniform"),
                     IC("spatial_shift", s, kinds=["trace"], spatial="shift"), IC("spatial_uniform", s, kinds=["trace"], spatial="uniform"),
                     IC("fixed_partition", s, kinds=["trace"], ablate=["no_anat"])]
    if PILOT:
        plan = plan[:2]
    for i, j in enumerate(plan):
        json.dump(j, open(f"{QDIR}/{i:02d}_{j['tag']}_s{j.get('seed', 0)}.json", "w"))
    procs = []
    for w in range(max(1, torch.cuda.device_count())):
        log = open(f"/kaggle/working/worker{w}.log", "w")
        procs.append(subprocess.Popen([sys.executable, "/kaggle/working/trace_run.py", "worker", str(w)], stdout=log,
                                      stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(w))))
        time.sleep(30)
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        print(time.strftime("%H:%M"), "done", len([f for f in os.listdir(QDIR) if ".done" in f]), "of", len(plan), flush=True)
    for w in range(len(procs)):
        print(f"--- worker{w} tail ---\n", open(f"/kaggle/working/worker{w}.log").read()[-3000:])
    for dset in (["vindr"] if RUN_SET in ("A", "E") else ["iu"]):
        subprocess.run([sys.executable, "/kaggle/working/trace_run.py", "report"], env=dict(env, TRACE_DATASET=dset))
    print("FAILED:", glob.glob("/kaggle/working/failed/*"))

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "prep":
        prep()
    elif a and a[0] == "worker":
        worker(a[1])
    elif a and a[0] == "job":
        run_job(json.load(open(a[1])))
    elif a and a[0] == "report":
        report()
    else:
        driver()
