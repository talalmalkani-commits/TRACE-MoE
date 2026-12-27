"""Fig. 1 (Machine Learning version, v2): flat vector schematic of TRACE-MoE with one real worked example.

The radiograph is IU-CXR test image 1936_IM-0606-1001 (Kaggle raddar/chest-xrays-indiana-university, labels Cardiomegaly
and Support Devices). Region outlines are the 0.5 contours of the spatial prior pi used by the model. All numbers in the
figure are the outputs of the seed-42 TRACE-MoE model for this image and the label Cardiomegaly, read from
outputs/trace_moe/pair_seed42/trace/test_predictions.npz (gate weights, regional logit drops after blurring, probability,
decision). Writes PDF and SVG (vector) and 600-dpi PNG/TIFF.
Usage: python analysis/make_fig1_mlj_v2.py <radiograph.png> <test_predictions.npz> <out_prefix>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from PIL import Image
from scipy.ndimage import uniform_filter
import torch, torch.nn.functional as F

IMG, NPZ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.5, "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
INK, GREY, LINE = "#222222", "#6B6B6B", "#9A9A9A"
C = {"G": "#6B6B6B", "RL": "#0072B2", "LL": "#D55E00", "CM": "#009E73"}       # Okabe-Ito blue, vermillion, green
T = {"G": "#EEEEEE", "RL": "#E1EEF7", "LL": "#F9E6DA", "CM": "#DDF1EA"}
KEYS = ["G", "RL", "LL", "CM"]; NAME = {"G": "global", "RL": "right lung", "LL": "left lung", "CM": "cardio-mediastinum"}

# ---- real values for the worked example (test index of this image, label Cardiomegaly)
z = np.load(NPZ, allow_pickle=True); ids = [str(i) for i in z["image_id"]]
k = ids.index("1936_IM-0606-1001.dcm.png"); c = 1
gate = z["gate"][k, c]; drop = z["faith_D"][k, c]; prob = float(z["p"][k, c]); dec = int(z["dec"][k, c])
assert dec == 0 and z["Y"][k, c] == 1

# ---- image and prior (same Gaussian prior as the model: 8x8 grid, bilinear upsampling)
def gauss_prior(h, w, specs):
    v = np.linspace(0, 1, h)[:, None]; u = np.linspace(0, 1, w)[None, :]
    g = lambda cu, cv, su, sv: np.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))
    P = np.stack([g(*s) for s in specs] + [np.full((h, w), 0.15)]) + 1e-4
    return P / P.sum(0, keepdims=True)
PRI = gauss_prior(8, 8, [(0.30, 0.45, 0.12, 0.22), (0.70, 0.45, 0.12, 0.22), (0.52, 0.58, 0.09, 0.24)])
S = 256
up = lambda m: F.interpolate(torch.tensor(m)[None, None].float(), size=(S, S), mode="bilinear", align_corners=False)[0, 0].numpy()
U = [up(PRI[i]) for i in range(4)]
HARD = np.argmax(np.stack(U), 0)                       # hard region of the prior partition (3 = background)
from scipy.ndimage import gaussian_filter
def _closed(m):
    m = m.astype(np.float32); m[:4], m[-4:], m[:, :4], m[:, -4:] = 0, 0, 0, 0; return gaussian_filter(m, 2.0)
REG = [_closed(HARD == i) for i in range(3)]
x = np.asarray(Image.open(IMG).convert("L").resize((S, S), Image.BOX), np.float32) / 255
Mcm = U[2] / U[2].max(); x_cf = (1 - Mcm) * x + Mcm * uniform_filter(x, size=33, mode="nearest")

fig = plt.figure(figsize=(7.2, 3.55)); ax = fig.add_axes([0, 0, 1, 1]); W, H = 180, 88.75
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def rect(x0, y0, w, h, fc="white", ec=LINE, lw=0.6, ls="-", z=2):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def arr(p0, p1, col=INK, lw=0.6, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=5.5, color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=3))
def line(xs, ys, col=INK, lw=0.6, ls="-"):
    ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=3, solid_capstyle="butt")
def txt(x0, y0, s, size=6.5, ha="center", va="center", col=INK, w="normal", st="normal"):
    ax.text(x0, y0, s, fontsize=size, ha=ha, va=va, color=col, weight=w, style=st, zorder=5, linespacing=1.25)
def panel(x0, y0, s):
    txt(x0, y0, s, size=7.2, ha="left", va="top", w="bold")
def image(arr_, x0, y0, s, contours=(0, 1, 2)):
    ax.imshow(arr_, cmap="gray", vmin=0, vmax=1, extent=(x0, x0 + s, y0, y0 + s), zorder=2, interpolation="lanczos")
    yy, xx = np.mgrid[0:S, 0:S]
    for i in contours:
        key = ["RL", "LL", "CM"][i]
        ax.contour(x0 + (xx + 0.5) / S * s, y0 + s - (yy + 0.5) / S * s, np.pad(REG[i], 0)[:, :], levels=[0.5], colors=[C[key]], linewidths=0.8, zorder=3)
    rect(x0, y0, s, s, fc="none", ec=INK, lw=0.5, z=4)

# ================= (a) model, top band
panel(2, H - 1.5, "a  Model")
yA = 52; s = 26
image(x, 4, yA, s)
txt(4 + s / 2, yA - 3.2, "input image with\nspatial prior $\\pi$", size=6, col=GREY)
# encoder trapezoid
ex = 36; ax.add_patch(Polygon([[ex, yA + 1], [ex, yA + s - 1], [ex + 15, yA + s - 6], [ex + 15, yA + 6]], closed=True, fc="#F4F4F4", ec=INK, lw=0.6, zorder=2))
txt(ex + 7.5, yA + s / 2 + 2.2, "encoder", w="bold"); txt(ex + 7.5, yA + s / 2 - 2.2, "ConvNeXt-T", size=6, col=GREY)
arr((4 + s + 0.8, yA + s / 2), (ex - 0.4, yA + s / 2))
# soft partition
px = 57; rect(px, yA, 26, s, fc="white")
txt(px + 13, yA + s - 4, "soft partition", w="bold")
txt(px + 13, yA + s - 10.5, "$P=\\mathrm{softmax}(\\log\\pi+\\gamma)$", size=6.3)
txt(px + 13, yA + 8.0, "regions follow the prior,\ncorrected per image;\nno segmentation labels", size=5.7, col=GREY)
arr((ex + 15.4, yA + s / 2), (px - 0.4, yA + s / 2))
# experts
qx = 89; ew, eh = 21, 5.0; ys_ = [yA + s - eh - 0.5 - i * 6.6 for i in range(4)]
for key, yy in zip(KEYS, ys_):
    rect(qx, yy, ew, eh, fc=T[key], ec=C[key], lw=0.7); txt(qx + ew / 2, yy + eh / 2, NAME[key], size=5.9)
    line([px + 26, qx - 0.3], [yy + eh / 2] * 2, col=C[key], lw=0.7)
txt(qx + ew / 2, yA + s + 2.6, "experts", w="bold")
# label gate + mixture
gx = 116; rect(gx, yA, 25, s, fc="white")
txt(gx + 12.5, yA + s - 4, "label-specific gate", w="bold")
txt(gx + 12.5, yA + s - 10.5, "$z_c=\\sum_k\\, g_{c,k}\\, z_{c,k}$", size=6.5)
txt(gx + 12.5, yA + 8.0, "one weight per expert\nand label; read as the\nexplanation of label $c$", size=5.7, col=GREY)
for yy in ys_: arr((qx + ew + 0.3, yy + eh / 2), (gx - 0.4, yA + s / 2 + (yy + eh / 2 - (yA + s / 2)) * 0.35), col=LINE, lw=0.5)
# real gate weights of the example
bx = 148; arr((gx + 25.4, yA + s / 2), (bx - 1.2, yA + s / 2))
txt(bx + 14.5, yA + s + 2.6, "example: Cardiomegaly", w="bold")
bw = 17
for i, key in enumerate(KEYS):
    yy = yA + s - 5.5 - i * 6.0
    txt(bx + 7.6, yy, {"G": "G", "RL": "RL", "LL": "LL", "CM": "CM"}[key], size=6, ha="right", col=C[key], w="bold")
    rect(bx + 9, yy - 1.7, bw, 3.4, fc="#F6F6F6", ec="none", z=2)
    rect(bx + 9, yy - 1.7, bw * gate[i], 3.4, fc=C[key], ec="none", z=3)
    txt(bx + 9 + bw * gate[i] + 1.0, yy, f"{gate[i]:.2f}", size=5.8, ha="left")
txt(bx + 9 + bw / 2, yA - 1.2, "gate weight $g_{c,k}$", size=5.8, col=GREY)

# ================= (b) counterfactual training, bottom left
yb = 4; panel(2, 42.6, "b  Counterfactual gate consistency (training only)")
rect(2, yb - 1, 104, 37.2, fc="none", ec=LINE, lw=0.6, ls=(0, (3, 2)), z=1)
s2 = 24
image(x, 6, yb + 6, s2, contours=(2,)); txt(6 + s2 / 2, yb + 2.8, "$x$", size=6.5)
image(x_cf, 40, yb + 6, s2, contours=(2,)); txt(40 + s2 / 2, yb + 2.8, "$T_r x$: region $r$ blurred", size=6)
arr((6 + s2 + 1, yb + 6 + s2 / 2), (40 - 1, yb + 6 + s2 / 2)); txt(6 + s2 + 4.5, yb + 6 + s2 / 2 + 2.6, "$T_r$", size=6.3)
# real drops
dx = 72; txt(dx + 15, yb + 31.8, "logit drop $\\Delta_c^{(r)}=z_c(x)-z_c(T_r x)$", size=6)
for i, key in enumerate(["RL", "LL", "CM"]):
    yy = yb + 26 - i * 5.6
    txt(dx + 5.2, yy, key, size=6, ha="right", col=C[key], w="bold")
    rect(dx + 6.5, yy - 1.6, 19, 3.2, fc="#F6F6F6", ec="none")
    rect(dx + 6.5, yy - 1.6, 19 * max(drop[i + 0], 0) / 1.0, 3.2, fc=C[key], ec="none", z=3)
    txt(dx + 6.5 + 19 * max(drop[i], 0) + 1.0, yy, f"{drop[i]:.2f}", size=5.8, ha="left")
txt(dx + 16, yb + 8.4, "necessity: $\\Delta_c^{(r)}\\geq m\\,\\mathrm{sg}(g_{c,r})$ if $y_c=1$\ninvariance: $\\Delta_c^{(r)}\\approx 0$ if $\\mathrm{sg}(g_{c,r})<\\tau$", size=5.9)
txt(dx + 16, yb + 1.9, "sg: stop-gradient, the gate is held fixed", size=5.5, col=GREY, st="italic")
arr((qx + ew / 2, yb + 36.2), (qx + ew / 2, ys_[-1] - 0.5), col=INK, lw=0.6, ls=(0, (3, 2)))
txt(qx + ew / 2 - 1.5, yb + 40.6, "losses update encoder, partition and experts", size=5.6, ha="right", col=GREY, st="italic")

# ================= (c) conformal deferral, bottom right
panel(110, 42.6, "c  Conformal deferral (test time)")
rect(110, yb - 1, 68, 37.2, fc="none", ec=LINE, lw=0.6, z=1)
txt(144, yb + 30.0, "calibrated probability $\\hat p_c$, MC-dropout uncertainty, expert conflict", size=5.8)
txt(144, yb + 24.0, "one conformal threshold per label (calibration set):\n$\\Pr(\\mathrm{miss}\\mid y_c=1)\\leq\\alpha$ for every label", size=6.0)
cw = 19
for i, (lab, sub, col) in enumerate([("Predict", "one class", "#E3F1E8"), ("Review", "both classes", "#FBF1D9"), ("Abstain", "empty set or\nhigh conflict", "#F8E1E1")]):
    x0 = 113 + i * (cw + 2.5); rect(x0, yb + 7.5, cw, 9.5, fc=col, ec=LINE)
    txt(x0 + cw / 2, yb + 14.2, lab, w="bold"); txt(x0 + cw / 2, yb + 10.2, sub, size=5.5, col=GREY)
arr((144, yb + 21.0), (144, yb + 17.6))
txt(144, yb + 3.2, f"example (Cardiomegaly): $\\hat p_c$ = {prob:.2f}, decision Predict (positive)", size=5.8)
arr((bx + 27, yA - 3.0), (bx + 27, yb + 36.2))

for ext in ["pdf", "svg"]:
    fig.savefig(f"{OUT}.{ext}")
fig.savefig(f"{OUT}.png", dpi=600); fig.savefig(f"{OUT}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
print("gate", gate.round(3), "drop", drop.round(3), "p", round(prob, 3))
