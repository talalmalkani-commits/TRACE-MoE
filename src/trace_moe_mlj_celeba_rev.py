# TRACE-MoE on CelebA (second, non-medical benchmark for the Machine Learning journal version).
# Same model, losses, conformal triage and evaluation as src/trace_moe_revision3.py; only the data layer, the spatial
# partition prior (face regions instead of thoracic regions) and the attribute-region relevance prior change.
# Regions: EYE (eyes and brows), MTH (mouth and chin), TOP (hair / top of head), BG. Experts: G, EYE, MTH, TOP.
# The CXR-specific shared lung expert and asymmetry token are not used (no left/right pairing); metadata input is null.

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
    DATASET = "celeba"
    CELEBA_ROOT = "auto"
    CELEBA_TRAIN, CELEBA_VAL, CELEBA_CAL = 40_000, 5_000, 10_000
    IU_ROOT = "auto"
    MIMIC_ROOT = "/kaggle/input/datasets/wasifnafee/mimic-cxr"
    MIMIC_PATIENTS_CSV = None
    NIH_ROOT = "auto"
    EXTERNAL = None
    EXTERNAL_ROOT = "/kaggle/input"
    EXTERNAL_CSV = "valid.csv"
    EXTERNAL_MAX = None                  # None = full official NIH test list
    OUT = "/kaggle/working/trace_moe"
    RUN_TAG = "trace"
    IMG_SIZE = 224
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

if CFG.DATASET == "celeba":  # 40k train images: shorter schedule
    CFG.EPOCHS, CFG.PATIENCE, CFG.BATCH, CFG.WARMUP_EPOCHS, CFG.N_BOOT = 6, 2, 32, 1, 500
if CFG.DATASET == "iu":  # ~3.8k frontal images: longer training, larger calibration/test shares
    CFG.EPOCHS, CFG.PATIENCE, CFG.BATCH, CFG.WARMUP_EPOCHS = 40, 8, 32, 2
    CFG.VAL_FRAC, CFG.CAL_FRAC, CFG.TEST_FRAC_IF_NO_SPLIT = 0.10, 0.15, 0.20
    CFG.N_FAITH, CFG.LR_BACKBONE = 1000, 5e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = CFG.AMP and DEVICE.type == "cuda"
EXPERTS = ["G", "EYE", "MTH", "TOP"]
PARTS = ["EYE", "MTH", "TOP", "BG"]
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
    "cardiomediastinal": ((0.20, 0.05, 0.05, 0.70), ["Cardiomegaly", "Enlarged Cardiomediastinum", "Hernia"]),
    "pleural_lateral":   ((0.20, 0.35, 0.35, 0.10), ["Effusion", "Pleural Effusion", "Pneumothorax",
                                                     "Pleural_Thickening", "Pleural Other"]),
    "focal_parenchymal": ((0.25, 0.32, 0.32, 0.11), ["Nodule", "Mass", "Lung Lesion", "Calcified Granuloma", "Atelectasis", "Consolidation",
                                                     "Pneumonia", "Infiltration", "Lung Opacity"]),
    "diffuse":           ((0.40, 0.25, 0.25, 0.10), ["Edema", "Emphysema", "Fibrosis"]),
    "global":            ((0.70, 0.10, 0.10, 0.10), ["Fracture", "Support Devices"]),
}

CELEBA_GROUPS = {
    "EYE": ["Arched_Eyebrows", "Bags_Under_Eyes", "Bushy_Eyebrows", "Eyeglasses", "Narrow_Eyes"],
    "MTH": ["5_o_Clock_Shadow", "Big_Lips", "Double_Chin", "Goatee", "Mouth_Slightly_Open", "Mustache", "No_Beard",
            "Smiling", "Wearing_Lipstick"],
    "TOP": ["Bald", "Bangs", "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Receding_Hairline", "Straight_Hair",
            "Wavy_Hair", "Wearing_Hat"],
}
_CELEBA_W = {"EYE": (0.25, 0.55, 0.10, 0.10), "MTH": (0.25, 0.10, 0.55, 0.10), "TOP": (0.25, 0.10, 0.10, 0.55)}

def relevance_prior(labels):
    if CFG.DATASET == "celeba":
        R = np.tile(np.array([0.70, 0.10, 0.10, 0.10], np.float32), (len(labels), 1))
        for g, names in CELEBA_GROUPS.items():
            for i, l in enumerate(labels):
                if l in names:
                    R[i] = _CELEBA_W[g]
        return torch.tensor(R / R.sum(1, keepdims=True))
    return _relevance_prior_cxr(labels)

def _relevance_prior_cxr(labels):
    R = np.full((len(labels), 4), 0.25, np.float32)
    for w, names in _PRIOR_GROUPS.values():
        for i, l in enumerate(labels):
            if l in names:
                R[i] = w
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

FACE_GEOM = {}

def _find_dir_with(base, fname):
    for d, dirs, files in os.walk(base, followlinks=True):
        if fname in files:
            return d
    raise FileNotFoundError(f"{fname} not found under {base}:\n{list_inputs(base)}")

def build_celeba(cfg):
    root = find_root(cfg.CELEBA_ROOT, "list_attr_celeba.csv")
    attr = pd.read_csv(Path(root) / "list_attr_celeba.csv")
    part = pd.read_csv(Path(root) / "list_eval_partition.csv")
    lm = pd.read_csv(Path(root) / "list_landmarks_align_celeba.csv")
    img_dir = _find_dir_with(root, "000001.jpg")
    labels = [c for c in attr.columns if c != "image_id"]
    df = attr.merge(part, on="image_id")
    df[labels] = (df[labels].values > 0).astype(np.float32)
    rng = np.random.RandomState(cfg.SPLIT_SEED)
    pil = PILOT
    ntr, nva, nca = (2000, 500, 1000) if pil else (cfg.CELEBA_TRAIN, cfg.CELEBA_VAL, cfg.CELEBA_CAL)
    tr = np.array(df.index[df.partition == 0]); rng.shuffle(tr); tr = np.sort(tr[:ntr])
    va = np.array(df.index[df.partition == 1]); rng.shuffle(va)
    cal, va = np.sort(va[nva:nva + nca]), np.sort(va[:nva])
    te = np.array(df.index[df.partition == 2])
    if pil:
        rng.shuffle(te); te = np.sort(te[:1000])
    split = pd.Series("drop", index=df.index)
    split[tr], split[va], split[cal], split[te] = "train", "val", "calib", "test"
    df["split"] = split.values
    df = df[df.split != "drop"].reset_index(drop=True)
    out = pd.DataFrame({"image_id": df.image_id.values, "path": [os.path.join(img_dir, f) for f in df.image_id],
                        "pid": df.image_id.values, "age": np.nan, "sex": np.nan, "view": "UNK", "orig_w": 178.0,
                        "orig_h": 218.0, "split": df.split.values})
    out = pd.concat([out, df[labels].reset_index(drop=True)], axis=1)
    # mean landmark positions (aligned 178x218 images, crop rows 20..198) -> centres of the face-region priors
    L = lm[lm.image_id.isin(set(out.image_id[out.split == "train"]))]
    u = lambda c: float(L[c].mean() / 178.0); v = lambda c: float((L[c].mean() - 20.0) / 178.0)
    FACE_GEOM.update(eye_u=(u("lefteye_x") + u("righteye_x")) / 2, eye_v=(v("lefteye_y") + v("righteye_y")) / 2,
                     mouth_u=(u("leftmouth_x") + u("rightmouth_x")) / 2, mouth_v=(v("leftmouth_y") + v("rightmouth_y")) / 2,
                     nose_v=v("nose_y"))
    print("[CelebA]", out.split.value_counts().to_dict(), "| face geometry", {k: round(x, 3) for k, x in FACE_GEOM.items()})
    return out, labels

def load_rgb_face(path, S):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[20:198]
    return cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)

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
        shp = (N, S, S, 3) if cfg.DATASET == "celeba" else (N, S, S)
        loader = load_rgb_face if cfg.DATASET == "celeba" else load_resize
        mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=shp)
        t0 = time.time()
        with Pool(max(1, cfg.NUM_WORKERS)) as pool:
            for i, img in enumerate(pool.imap(partial(loader, S=S), df.path.tolist(), chunksize=64)):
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
                shp = (self.n_cache, self.S, self.S, 3) if CFG.DATASET == "celeba" else (self.n_cache, self.S, self.S)
                self.mm = np.memmap(self.cache, dtype=np.uint8, mode="r", shape=shp)
            img = np.array(self.mm[self.cidx[i]])
        else:
            img = load_rgb_face(self.paths[i], self.S) if CFG.DATASET == "celeba" else load_resize(self.paths[i], self.S)
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous() if img.ndim == 3 else torch.from_numpy(img)[None]
        return (img, torch.from_numpy(self.Y[i]), torch.from_numpy(self.M[i]),
                torch.from_numpy(self.meta[i]), i)

def gpu_aug(x, s=1.0):
    B, dev = x.size(0), x.device
    r = lambda: torch.rand(B, device=dev) * 2 - 1
    ang, sc, tx, ty = r() * math.radians(7) * s, 1 + r() * 0.08 * s, r() * 0.05 * s, r() * 0.05 * s
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    if CFG.DATASET == "celeba":
        theta[:, 0, :2] = theta[:, 0, :2] * torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)[:, None]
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

def anatomical_log_prior(h, w, device):
    key = (h, w, str(device))
    if key not in _PRIOR_CACHE:
        v = torch.linspace(0, 1, h, device=device)[:, None]
        u = torch.linspace(0, 1, w, device=device)[None, :]
        g = lambda cu, cv, su, sv: torch.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))
        if CFG.DATASET == "celeba":
            G_ = FACE_GEOM or dict(eye_u=0.5, eye_v=0.51, mouth_u=0.5, mouth_v=0.74)
            P = torch.stack([g(G_["eye_u"], G_["eye_v"] - 0.02, 0.22, 0.08), g(G_["mouth_u"], G_["mouth_v"] + 0.04, 0.15, 0.09),
                             g(0.50, 0.08, 0.40, 0.12), torch.full((h, w), 0.15, device=device)]) + 1e-4
        else:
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
        self.paired = cfg.DATASET != "celeba"
        if not self.paired:  # three unpaired regions, each with its own projection and expert
            del self.proj_lung, self.side, self.asym, self.exp_lung
            self.proj_r = nn.ModuleList([mk() for _ in range(3)])
            self.exp_r = nn.ModuleList([Expert(d, C) for _ in range(3)])
        self.stab_head = nn.Sequential(nn.Linear(d + 4, 64), nn.GELU(), nn.Linear(64, 1))
        self.meta_enc = nn.Sequential(nn.Linear(meta_dim, 32), nn.GELU())
        self.meta_null = nn.Parameter(torch.zeros(32))
        self.gate_red = nn.Linear(d, 64)
        self.gate_mlp = nn.Sequential(nn.Linear(4 * 64 + 4 + 32, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, C * 4))
        nn.init.zeros_(self.gate_mlp[-1].weight); nn.init.zeros_(self.gate_mlp[-1].bias)
        self.register_buffer("R0", R0.clone())
        self.R_logit = nn.Parameter(R0.clamp_min(1e-4).log().clone())
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.mc_dropouts = [m for mod in [self.exp_g, getattr(self, "exp_lung", None) or self.exp_r, self.exp_c, self.gate_mlp]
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
        if not self.paired:
            f = torch.stack([self.proj_g(self.gem(Fm.float()).to(Fm.dtype))] +
                            [self.proj_r[r](pooled[:, r]) for r in range(3)], 1)
            return f, logP
        f = torch.stack([self.proj_g(self.gem(Fm.float()).to(Fm.dtype)),
                         self.proj_lung(pooled[:, 0]) + self.side[0],
                         self.proj_lung(pooled[:, 1]) + self.side[1],
                         self.proj_c(pooled[:, 2])], 1)
        return f, logP

    def heads(self, f, meta, meta_keep=None):
        B, K = f.size(0), 4
        if not self.paired:
            Z = torch.stack([self.exp_g(f[:, 0])] + [self.exp_r[r](f[:, r + 1]) for r in range(3)], 1)
        else:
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
    w = {"cls": 1, "exp": cfg.W_EXP, "stab": cfg.W_STAB, "sh": cfg.W_SH, "prior": cfg.W_PRIOR, "part": cfg.W_PART,
         "nec": cfg.W_CF, "inv": cfg.W_CF * cfg.W_INV}
    return sum(w[k] * v for k, v in L.items()), {k: float(v) for k, v in L.items()}

def baseline_losses(model, x, y, m, meta, cfg, epoch):
    o = model(gpu_aug(x), meta)
    l = masked_bce(o["logits"], y, m)
    return l, {"cls": float(l)}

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
    loss_fn = trace_losses if kind == "trace" else (plain_moe_losses if kind == "plain_moe" else baseline_losses)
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
            lp = anatomical_log_prior(Pm.shape[2], Pm.shape[3], Pm.device).exp().float()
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

ABL_VARIANTS = [[], ["no_anat"], ["no_rel"], ["no_stab"], ["no_rel", "no_stab"],
                ["uniform_gate"], ["single_expert"]] + [[f"drop_{e}"] for e in EXPERTS]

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
ANALYSES = {}  # the CXR-specific analyses (xai, bbox_asym, unc, dup) are not run on CelebA

# ===================== Multi-seed / multi-baseline runner (added for the AIIM revision) =====================
import subprocess, sys, shutil
PILOT_DEFAULT = "0"
PILOT = os.environ.get("PILOT", PILOT_DEFAULT) == "1"
QDIR = "/kaggle/working/queue"
if PILOT:
    CFG.EPOCHS, CFG.N_BOOT, CFG.EXTERNAL_MAX, CFG.CF_START_EPOCH, CFG.MC_SAMPLES, CFG.N_FAITH = 1, 50, 300, 0, 5, 300
CFG.OUT = os.environ.get("TRACE_OUT", "/kaggle/working/trace_moe")
QDIR = os.environ.get("TRACE_QDIR", QDIR)

def setup_data(cfg):
    if cfg.DATASET == "celeba":
        df, labels = build_celeba(cfg)
    else:
        cfg.IU_ROOT = find_root(cfg.IU_ROOT, "indiana_reports.csv")
        df, labels = build_iu(cfg.IU_ROOT)
        df = patient_split(df, cfg)
    R0 = relevance_prior(labels)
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
    info = {"dataset": CFG.DATASET, "face_geometry": FACE_GEOM, "labels": labels, "split_sizes": df.split.value_counts().to_dict(), "n_reports": int(df.pid.nunique()),
            "positives": {l: {s: int(df.loc[df.split == s, l].sum()) for s in ["train", "val", "calib", "test"]} for l in labels},
            "R0": R0.numpy().round(3).tolist()}
    e, name = load_external(CFG, labels)
    if e is not None:
        build_cache(e, CFG)
        info["external"] = {"name": name, "n": int(len(e)), "patients": int(e.pid.nunique()),
                            "positives": {l: int((e[l] == 1).sum()) for l in labels if (e[l] >= 0).any()}}
    json.dump(info, open(Path(CFG.OUT) / "data_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1))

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
    json.dump(res, open(out_json, "w"), indent=1); print("cost", json.dumps(res), flush=True)
    return res

def run_job(job):
    cfg = CFG
    cfg.ABLATE = job.get("ablate", [])
    if job["tag"] in ANALYSES:
        return ANALYSES[job["tag"]](job)
    cfg.PRETRAINED, cfg.DROP_PATH = True, 0
    cfg.BACKBONE = {"densenet": "densenet121.tv_in1k", "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k"}.get(
        job.get("backbone"), "convnext_tiny.fb_in22k_ft_in1k")
    df, labels, R0, dsets = setup_data(cfg)
    seed = job["seed"]; run_dir = Path(cfg.OUT) / f"{job['tag']}_seed{seed}"; run_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"job": job, **{k: v for k, v in vars(cfg).items() if not k.startswith("_")}},
              open(run_dir / "config.json", "w"), indent=1, default=str)
    base_P = None; t0 = time.time()
    for kind in job["kinds"]:
        cfg.ABLATE = job.get("ablate", []) if kind == "trace" else []
        if cfg.DATASET == "celeba" and kind == "trace":
            cfg.ABLATE = list(cfg.ABLATE) + ["no_meta"]
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        m = train_model(kind, cfg, dsets["train"], dsets["val"], len(labels), R0, seed, run_dir)
        _peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None
        _h = pd.read_csv(run_dir / f"{kind}_history.csv")
        measure_cost(m, dsets["test"], cfg, run_dir / f"{kind}_cost.json", _peak, float(_h.sec.mean()))
        s, P, T, cp = evaluate(kind, m, cfg, dsets, labels, R0, run_dir, baseline_test=base_P if kind == "trace" else None)
        if kind == "baseline":
            base_P = P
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
            run_job(job); os.rename(dst, dst.replace(".claimed", ".done"))
        except Exception:
            import traceback; tb = traceback.format_exc(); print(tb, flush=True)
            open(f"{CFG.OUT}/FAILED_{job['tag']}_s{job.get('seed', 0)}.txt", "w").write(tb)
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
    r = subprocess.run([sys.executable, "/kaggle/working/trace_run.py", "prep"], capture_output=True, text=True, env=env)
    print(r.stdout[-8000:], r.stderr[-4000:], "prep min", round((time.time() - t0) / 60, 1), flush=True)
    os.makedirs(QDIR, exist_ok=True)
    P = lambda s: {"tag": "pair", "kinds": ["baseline", "trace"], "seed": s, "external": True, "keep_ckpt": False}
    N = lambda s: {"tag": "trace_nocf", "kinds": ["trace"], "ablate": ["no_cf"], "seed": s, "external": True, "keep_ckpt": False}
    D = lambda s: {"tag": "densenet", "kinds": ["baseline"], "backbone": "densenet", "seed": s, "external": True}
    M = lambda s: {"tag": "plain_moe", "kinds": ["plain_moe"], "seed": s, "external": True}
    V = lambda s: {"tag": "vit", "kinds": ["baseline"], "backbone": "vit", "seed": s, "external": True}
    T3 = lambda s: {"tag": "r3_trace", "kinds": ["trace"], "seed": s, "external": True, "null_meta": True, "keep_ckpt": True}
    N3 = lambda s: {"tag": "r3_nocf", "kinds": ["trace"], "ablate": ["no_cf"], "seed": s, "external": True, "null_meta": True, "keep_ckpt": True}
    CP = lambda s: {"tag": "celeba_pair", "kinds": ["baseline", "trace"], "seed": s}
    CN = lambda s: {"tag": "celeba_nocf", "kinds": ["trace"], "ablate": ["no_cf"], "seed": s}
    CR = lambda s: {"tag": "celeba_norel", "kinds": ["trace"], "ablate": ["no_rel"], "seed": s}
    seeds = [int(v) for v in os.environ.get("CELEBA_SEEDS", "42,7,123").split(",")]
    plan = ([CP(seeds[0])] if PILOT else [CP(s) for s in seeds] + [CN(s) for s in seeds] + [CR(s) for s in seeds])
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
    report()

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "prep":
        prep()
    elif a and a[0] == "worker":
        worker(a[1])
    else:
        driver()
