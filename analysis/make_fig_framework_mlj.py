"""Fig. 1 of the Machine Learning journal version: the general TRACE-MoE framework with its two instances.

Inputs: a real IU-CXR radiograph (3_IM-1384-1001.dcm.png from the Kaggle IU-CXR release) and the mean of 3,000 CelebA
training images (face crop as in the pipeline). Region outlines are the 0.5 contours of the spatial priors used by the
model (8x8 feature grid for CXR, 7x7 for CelebA, bilinearly upsampled). Outputs PDF, SVG and 600-dpi PNG/TIFF.
Usage: python analysis/make_fig_framework_mlj.py <cxr_png> <celeba_mean_png> <out_prefix>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon
from PIL import Image
from scipy.ndimage import uniform_filter, zoom

CXR_PATH, FACE_PATH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
INK, MUTE = "#1A1A1A", "#4D4D4D"
COL = {0: "#5A5A5A", 1: "#2C6FB7", 2: "#D9732E", 3: "#2E9152"}      # global, region 1, region 2, region 3
FILL = {0: "#EFEFEF", 1: "#E3EDF8", 2: "#FBEADF", 3: "#E2F2E7"}
FACE_GEOM = dict(eye_u=0.4972, eye_v=0.5122, mouth_u=0.4967, mouth_v=0.7425)   # mean landmarks of the 40k training images


def gauss_prior(h, w, specs):
    v = np.linspace(0, 1, h)[:, None]; u = np.linspace(0, 1, w)[None, :]
    g = lambda cu, cv, su, sv: np.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))
    P = np.stack([g(*s) for s in specs] + [np.full((h, w), 0.15)]) + 1e-4
    return P / P.sum(0, keepdims=True)


def up(m, S):
    import torch, torch.nn.functional as F
    return F.interpolate(torch.tensor(m)[None, None].float(), size=(S, S), mode="bilinear", align_corners=False)[0, 0].numpy()


CXR_P = gauss_prior(8, 8, [(0.30, 0.45, 0.12, 0.22), (0.70, 0.45, 0.12, 0.22), (0.52, 0.58, 0.09, 0.24)])
G = FACE_GEOM
FACE_P = gauss_prior(7, 7, [(G["eye_u"], G["eye_v"] - 0.02, 0.22, 0.08), (G["mouth_u"], G["mouth_v"] + 0.04, 0.15, 0.09),
                            (0.50, 0.08, 0.40, 0.12)])
cxr = np.asarray(Image.open(CXR_PATH).convert("L").resize((256, 256), Image.BOX), np.float32) / 255
face = np.asarray(Image.open(FACE_PATH).convert("RGB").resize((224, 224), Image.BOX), np.float32) / 255
M = up(CXR_P[0], 256); M = M / M.max()
cxr_cf = (1 - M) * cxr + M * uniform_filter(cxr, size=33, mode="nearest")


def box(ax, x, y, w, h, fc="#FFFFFF", ec=INK, lw=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))


def title(ax, x, y, t, size=7.6, color=INK):
    ax.text(x, y, t, ha="center", va="top", fontsize=size, weight="bold", color=color, zorder=4, linespacing=1.2)


def arrow(ax, p0, p1, color=INK, lw=0.8, ls="-", ms=7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=1.5,
                                 shrinkA=0, shrinkB=0))


def poly(ax, pts, color=INK, lw=0.8, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=1.5, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw)


def show(ax, im, cx, cy, size, P=None, S=None, labels=None, cmap="gray"):
    ext = (cx - size / 2, cx + size / 2, cy - size / 2, cy + size / 2)
    ax.imshow(im, cmap=cmap, vmin=0, vmax=1, extent=ext, zorder=3, interpolation="lanczos", aspect="auto")
    ax.add_patch(Rectangle((ext[0], ext[2]), size, size, fc="none", ec="#333333", lw=0.5, zorder=4))
    if P is not None:
        for r in range(3):
            ax.contour(up(P[r], S), levels=[0.5], colors=[COL[r + 1]], linewidths=1.0, extent=ext, origin="upper", zorder=4)
        for r, (u, v, t) in enumerate(labels):
            ax.text(ext[0] + size * u, ext[3] - size * v, t, color="white", fontsize=5.2, weight="bold", ha="center", va="center",
                    zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc=COL[r + 1], ec="none"))


fig, ax = plt.subplots(figsize=(7.48, 4.4)); ax.set_xlim(0, 180); ax.set_ylim(0, 106); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)

# ---- inputs (two instances) ----
show(ax, cxr, 12, 89, 17, CXR_P, 256, [(0.24, 0.28, "R1"), (0.76, 0.28, "R2"), (0.52, 0.80, "R3")])
ax.text(12, 79.4, "radiograph: right lung,\nleft lung, cardio-mediast.", ha="center", va="top", fontsize=5.6, color=MUTE)
show(ax, face, 12, 61, 17, FACE_P, 224, [(0.20, 0.50, "R1"), (0.50, 0.90, "R2"), (0.50, 0.10, "R3")])
ax.text(12, 51.4, "aligned face: eyes,\nmouth-chin, top of head", ha="center", va="top", fontsize=5.6, color=MUTE)
ax.text(12, 104.5, "Input $x$ + spatial prior $\\pi$", ha="center", va="top", fontsize=6.8, weight="bold", color=INK)

# ---- encoder ----
ax.add_patch(Polygon([[24, 85], [36, 80.5], [36, 65.5], [24, 61]], closed=True, fc="#FFFFFF", ec=INK, lw=1.0, zorder=2))
ax.text(29.8, 76.2, "Encoder\n$\\phi$", ha="center", va="center", fontsize=7.2, weight="bold", zorder=3)
ax.text(30.0, 68.6, "ConvNeXt-T\n$F\\in\\mathbb{R}^{d\\times h\\times w}$", ha="center", va="center", fontsize=5.6, zorder=3)
arrow(ax, (20.8, 89), (24.5, 76)); arrow(ax, (20.8, 61), (24.5, 70))

# ---- soft partition and region features ----
box(ax, 38, 55, 37, 47)
title(ax, 56.5, 100.5, "Soft partition from the prior")
ax.text(56.5, 94.6, "$P_r=\\mathrm{softmax}_r\\,(\\log\\pi_r+\\gamma_r(F))$", ha="center", va="center", fontsize=6.9, zorder=4)
ax.text(56.5, 90.6, "no segmentation labels", ha="center", va="center", fontsize=5.8, style="italic", color=MUTE, zorder=4)
rows = [(0, "global  $f_0$ = GeM$(F)$"), (1, "region 1  $f_1$"), (2, "region 2  $f_2$"), (3, "region 3  $f_3$")]
YS = [79, 71.5, 64, 56.5]
for (k, t), y in zip(rows, YS):
    ax.add_patch(FancyBboxPatch((40.5, y + 0.6), 32, 5.4, boxstyle="round,pad=0,rounding_size=0.8", fc=FILL[k], ec=COL[k], lw=0.9, zorder=3))
    ax.text(56.5, y + 3.3, t, ha="center", va="center", fontsize=6.4, color=INK, zorder=4)
ax.text(56.5, 87.0, "$f_r=\\sum P_rF/\\sum P_r$", ha="center", va="center", fontsize=6.2, color=MUTE, zorder=4)
arrow(ax, (36, 73), (38, 73))

# ---- experts ----
box(ax, 78, 55, 21, 47)
title(ax, 88.5, 100.5, "Experts")
ax.text(88.5, 92.0, "$z_k=\\mathcal{E}_k(f_k)\\in\\mathbb{R}^C$", ha="center", va="center", fontsize=6.6, zorder=4)
ax.text(88.5, 87.0, "(mirror regions may\nshare one expert)", ha="center", va="center", fontsize=5.4, style="italic", color=MUTE, zorder=4)
for k, y in enumerate(YS):
    ax.add_patch(FancyBboxPatch((80.5, y + 0.6), 16, 5.4, boxstyle="round,pad=0,rounding_size=0.8", fc=FILL[k], ec=COL[k], lw=0.9, zorder=3))
    ax.text(88.5, y + 3.3, f"$\\mathcal{{E}}_{k}$", ha="center", va="center", fontsize=7.0, zorder=4)
    arrow(ax, (72.5, y + 3.3), (80.5, y + 3.3), color=COL[k], lw=0.9, ms=6)

# ---- label-specific gate ----
box(ax, 102, 64, 40, 38, fc="#F6F6F6", lw=1.1)
title(ax, 122, 100.5, "Label-specific gate")
ax.text(122, 90.0, "$g_{c,k}=\\mathrm{softmax}_k\\,([\\mathrm{MLP}(h)]_{c,k}$\n$+\\log R_{c,k}+\\beta\\log\\hat{s}_k)$",
        ha="center", va="center", fontsize=6.6, linespacing=1.5, zorder=4)
ax.text(122, 79.0, "$z_c=\\sum_{k=0}^{K} g_{c,k}\\,z_{k,c}$", ha="center", va="center", fontsize=7.2, zorder=4)
ax.text(122, 72.0, "gate weights $g_{c,\\cdot}$ are read as the\nexplanation of label $c$", ha="center", va="center",
        fontsize=5.8, style="italic", color=MUTE, zorder=4)
for k, y in enumerate(YS):
    arrow(ax, (96.5, y + 3.3), (102, 76 + (y - 67) * 0.35), color=COL[k], lw=0.9, ms=6)

# ---- uncertainty ----
box(ax, 146, 64, 32, 38)
title(ax, 162, 100.5, "Uncertainty")
ax.text(162, 82.0, "temperature $T_c$\nMC dropout (20 head samples)\n\naleatoric, epistemic\nexpert conflict $U^{\\mathrm{conf}}_c$",
        ha="center", va="center", fontsize=6.0, linespacing=1.35, zorder=4)
arrow(ax, (142, 83), (146, 83))

# ---- counterfactual gate consistency (training) ----
box(ax, 2, 3, 74, 40, lw=1.1, ls=(0, (4, 2)))
title(ax, 39, 41.6, "Counterfactual gate consistency (training only)")
ext = (5, 21, 16, 32)
ax.imshow(cxr_cf, cmap="gray", vmin=0, vmax=1, extent=ext, zorder=3, interpolation="lanczos", aspect="auto")
ax.add_patch(Rectangle((5, 16), 16, 16, fc="none", ec="#333333", lw=0.5, zorder=4))
ax.contour(up(CXR_P[0], 256), levels=[0.5], colors=[COL[1]], linewidths=0.9, extent=ext, origin="upper", zorder=4)
ax.text(13, 14.6, "$T_r(x)$: blur region $r$", ha="center", va="top", fontsize=5.8, color=INK)
ax.text(13, 9.8, "$M_r=\\mathrm{sg}(P_r)$", ha="center", va="top", fontsize=5.6, color=MUTE)
ax.text(49, 33.0, "$\\Delta_c^{(r)}=z_c(x)-z_c(T_r x)$", ha="center", va="center", fontsize=7.0, zorder=4)
ax.text(49, 25.0, "necessity:  $\\Delta_c^{(r)}\\geq m\\,\\mathrm{sg}(g_{c,r})$  if $y_c=1$", ha="center", va="center", fontsize=6.5, zorder=4)
ax.text(49, 18.6, "invariance:  $\\Delta_c^{(r)}\\approx0$  if $\\mathrm{sg}(g_{c,r})<\\tau$", ha="center", va="center", fontsize=6.5, zorder=4)
ax.text(49, 9.0, "gate held constant: the losses can only be met\nby changing what the regional evidence does",
        ha="center", va="center", fontsize=5.8, style="italic", color=MUTE, linespacing=1.3, zorder=4)

# ---- label-region prior ----
box(ax, 79, 3, 40, 40)
title(ax, 99, 41.6, "Label–region prior $R^0$")
R0 = np.array([[.25, .55, .10, .10], [.25, .10, .55, .10], [.25, .10, .10, .55], [.70, .10, .10, .10]])
rl = ["eye attr.", "mouth attr.", "top attr.", "other"]
cm = matplotlib.colormaps["Greys"]
for i in range(4):
    ax.text(92.0, 30.2 - i * 5.0, rl[i], ha="right", va="center", fontsize=5.6, color=INK)
    for j in range(4):
        v = R0[i, j]
        ax.add_patch(Rectangle((93 + j * 5.6, 27.8 - i * 5.0), 5.4, 4.8, fc=cm(0.10 + 0.85 * v / 0.7), ec="white", lw=0.5, zorder=3))
        ax.text(95.7 + j * 5.6, 30.2 - i * 5.0, f"{v:.2f}", ha="center", va="center", fontsize=4.8,
                color="white" if v > 0.45 else INK, zorder=4)
for j in range(4):
    ax.text(95.7 + j * 5.6, 34.4, f"$\\mathcal{{E}}_{j}$", ha="center", va="center", fontsize=6.2, color=COL[j])
ax.text(99, 7.2, "CelebA instance shown; learned $R$\nis KL-anchored to $R^0$ (optional)", ha="center", va="center",
        fontsize=5.6, color=MUTE, linespacing=1.3)

# ---- conformal deferral ----
box(ax, 123, 3, 55, 54, lw=1.1)
title(ax, 150, 55.6, "Label-conditional conformal deferral")
ax.text(150, 47.6, "$\\mathcal{C}_c(x)=\\{v:s_c(x,v)\\leq\\hat{q}_{c,v}\\}$", ha="center", va="center", fontsize=6.9, zorder=4)
ax.text(150, 41.6, "$\\Pr(1\\in\\mathcal{C}_c\\mid y_c=1)\\geq1-\\alpha$  for every label", ha="center", va="center", fontsize=6.4, zorder=4)
ax.text(150, 36.4, "+ abstain if $U^{\\mathrm{conf}}_c$ > 98th calibration percentile", ha="center", va="center",
        fontsize=5.8, color=MUTE, zorder=4)
for i, (t, sub, fc) in enumerate((("Predict", "{0} or {1}", "#E2F2E7"), ("Review", "{0, 1}", "#FFF4D6"),
                                   ("Abstain", "$\\emptyset$ or high\nconflict", "#FBE1E1"))):
    x0 = 125.0 + i * 17.5
    ax.add_patch(FancyBboxPatch((x0, 6.5), 16, 22, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=INK, lw=0.7, zorder=3))
    ax.text(x0 + 8, 23.5, t, ha="center", va="center", fontsize=7.0, weight="bold", zorder=4)
    ax.text(x0 + 8, 13.5, sub, ha="center", va="center", fontsize=6.2, zorder=4, linespacing=1.2)

# ---- connectors ----
poly(ax, [(162, 64), (162, 57)])                                                   # uncertainty -> conformal
poly(ax, [(119, 23), (120.5, 23), (120.5, 60), (112, 60), (112, 64)], color=MUTE)    # prior -> gate
ax.text(113.6, 61.2, "$R$", fontsize=6.6, color=MUTE)
poly(ax, [(39, 43), (39, 50), (88.5, 50), (88.5, 55)], color=INK, ls=(0, (4, 2)))   # CF -> gate/experts
ax.text(62, 51.2, "aligns regional evidence with the gate weights", fontsize=5.8, style="italic", color=INK, ha="center")

for ext_ in ("pdf", "svg"):
    fig.savefig(f"{OUT}.{ext_}", bbox_inches="tight", pad_inches=0.03)
fig.savefig(f"{OUT}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
Image.open(f"{OUT}.png").convert("RGB").save(f"{OUT}.tif", compression="tiff_lzw", dpi=(600, 600))
print("saved", OUT)
