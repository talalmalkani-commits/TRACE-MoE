"""Fig. 1 (Machine Learning version, v3): flat vector schematic of TRACE-MoE with one real worked example.

The radiograph is IU-CXR test image 1936_IM-0606-1001 (Kaggle raddar/chest-xrays-indiana-university, labels Cardiomegaly
and Support Devices). Region outlines are the regions of the spatial prior pi used by the model (argmax of the prior
partition, background excluded). All numbers are outputs of the seed-42 TRACE-MoE model for this image and the label
Cardiomegaly, read from outputs/trace_moe/pair_seed42/trace/test_predictions.npz (gate weights, regional logit drops after
blurring, probability, decision). Font and colours match Figs. 2-4. Writes PDF and SVG (vector) and 600-dpi PNG/TIFF.
Usage: python analysis/make_fig1_mlj_v2.py <radiograph.png> <test_predictions.npz> <out_prefix>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from PIL import Image
from scipy.ndimage import uniform_filter, gaussian_filter
import torch, torch.nn.functional as F

IMG, NPZ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8.5, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
INK, GREY, LINE, HEAD = "#1F1F1F", "#555555", "#4A4A4A", "#EDEDED"
C = {"G": "#7A7A7A", "RL": "#2C6FB7", "LL": "#D9732E", "CM": "#3A8F55"}      # as in Figs. 2-4
KEYS = ["G", "RL", "LL", "CM"]; NAME = {"G": "global", "RL": "right lung", "LL": "left lung", "CM": "cardiac"}

z = np.load(NPZ, allow_pickle=True); ids = [str(i) for i in z["image_id"]]
k = ids.index("1936_IM-0606-1001.dcm.png"); c = 1
gate = z["gate"][k, c]; drop = z["faith_D"][k, c]; prob = float(z["p"][k, c]); dec = int(z["dec"][k, c])
assert dec == 0 and z["Y"][k, c] == 1

def gauss_prior(h, w, specs):
    v = np.linspace(0, 1, h)[:, None]; u = np.linspace(0, 1, w)[None, :]
    g = lambda cu, cv, su, sv: np.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))
    P = np.stack([g(*s) for s in specs] + [np.full((h, w), 0.15)]) + 1e-4
    return P / P.sum(0, keepdims=True)
PRI = gauss_prior(8, 8, [(0.30, 0.45, 0.12, 0.22), (0.70, 0.45, 0.12, 0.22), (0.52, 0.58, 0.09, 0.24)])
S = 256
up = lambda m: F.interpolate(torch.tensor(m)[None, None].float(), size=(S, S), mode="bilinear", align_corners=False)[0, 0].numpy()
U = [up(PRI[i]) for i in range(4)]; HARD = np.argmax(np.stack(U), 0)
def _closed(m):
    m = m.astype(np.float32); m[:4], m[-4:], m[:, :4], m[:, -4:] = 0, 0, 0, 0; return gaussian_filter(m, 2.0)
REG = [_closed(HARD == i) for i in range(3)]
x = np.asarray(Image.open(IMG).convert("L").resize((S, S), Image.BOX), np.float32) / 255
Mcm = (REG[2] > 0.5).astype(np.float32); Mcm = gaussian_filter(Mcm, 3)
x_cf = (1 - Mcm) * x + Mcm * uniform_filter(x, size=33, mode="nearest")

W, H = 180, 104
fig = plt.figure(figsize=(W / 25.4, H / 25.4)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def rect(x0, y0, w, h, fc="white", ec=LINE, lw=0.7, ls="-", z=2):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def block(x0, y0, w, h, title):
    rect(x0, y0, w, h); rect(x0, y0 + h - 6, w, 6, fc=HEAD, ec=LINE, z=2.1)
    txt(x0 + w / 2, y0 + h - 3, title, w="bold")
def arr(p0, p1, col=INK, lw=0.8, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=3))
def txt(x0, y0, s, size=8.5, ha="center", va="center", col=INK, w="normal", st="normal"):
    ax.text(x0, y0, s, fontsize=size, ha=ha, va=va, color=col, weight=w, style=st, zorder=5, linespacing=1.2)
def image(a, x0, y0, s, regions=(0, 1, 2)):
    ax.imshow(a, cmap="gray", vmin=0, vmax=1, extent=(x0, x0 + s, y0, y0 + s), zorder=2, interpolation="lanczos")
    yy, xx = np.mgrid[0:S, 0:S]
    for i in regions:
        ax.contour(x0 + (xx + 0.5) / S * s, y0 + s - (yy + 0.5) / S * s, REG[i], levels=[0.5], colors=[C[["RL", "LL", "CM"][i]]], linewidths=1.1, zorder=3)
    rect(x0, y0, s, s, fc="none", ec=INK, lw=0.6, z=4)
def bars(x0, ytop, keys, vals, step, bw, vmax=1.0):
    for i, (key, v) in enumerate(zip(keys, vals)):
        yy = ytop - i * step
        txt(x0, yy, key, ha="right", col=C[key], w="bold")
        rect(x0 + 1.5, yy - 1.9, bw, 3.8, fc="#F2F2F2", ec="none")
        rect(x0 + 1.5, yy - 1.9, bw * max(v, 0) / vmax, 3.8, fc=C[key], ec="none", z=3)
        txt(x0 + 1.5 + bw * max(v, 0) / vmax + 1.2, yy, f"{v:.2f}", ha="left")

# ---------------- (a) model
txt(1, H - 2.5, "(a) Model", ha="left", w="bold", size=9.5)
yA, hA = 60, 36; s = 30
image(x, 2, yA + 3, s); txt(2 + s / 2, yA - 0.5, "image $x$, prior $\\pi$")
ex = 37; ax.add_patch(Polygon([[ex, yA + 5], [ex, yA + hA - 3], [ex + 16, yA + hA - 9], [ex + 16, yA + 11]], closed=True, fc="white", ec=LINE, lw=0.7, zorder=2))
txt(ex + 8, yA + hA / 2 + 2.5, "encoder", w="bold"); txt(ex + 8, yA + hA / 2 - 2.5, "ConvNeXt-T", size=7.8)
arr((2 + s + 0.8, yA + hA / 2 + 1), (ex - 0.4, yA + hA / 2 + 1))
px = 58; block(px, yA, 26, hA, "soft partition")
txt(px + 13, yA + 18.5, "$P=\\mathrm{softmax}$\n$(\\log\\pi+\\gamma)$")
txt(px + 13, yA + 7, "no segmentation\nlabels", col=GREY)
arr((ex + 16.4, yA + hA / 2 + 1), (px - 0.4, yA + hA / 2 + 1))
qx, ew, eh = 89, 22, 6.0; ys_ = [yA + hA - 7 - i * 8.6 for i in range(4)]
txt(qx + ew / 2, yA + hA + 2.5, "experts", w="bold")
for key, yy in zip(KEYS, ys_):
    rect(qx, yy - eh / 2, ew, eh, fc="white", ec=C[key], lw=1.1); txt(qx + ew / 2, yy, NAME[key])
    ax.plot([px + 26, qx - 0.2], [yy, yy], color=C[key], lw=0.9, zorder=3)
gx = 117; block(gx, yA, 25, hA, "label gate")
txt(gx + 12.5, yA + 18, "$z_c=\\sum_k g_{c,k}\\,z_{c,k}$")
txt(gx + 12.5, yA + 8, "weights $g_{c,k}$ =\nexplanation", col=GREY)
for yy in ys_: arr((qx + ew + 0.3, yy), (gx - 0.4, yA + hA / 2 + (yy - yA - hA / 2) * 0.4), col=GREY, lw=0.6)
bx = 152; arr((gx + 25.4, yA + hA / 2), (bx - 6.5, yA + hA / 2))
txt(bx + 12, yA + hA + 2.5, "Cardiomegaly", w="bold")
bars(bx, yA + hA - 5, KEYS, gate, 7.6, 17); txt(bx + 9, yA + 1.5, "gate weights", col=GREY)

# ---------------- (b) training
yb, hb = 2, 50
txt(1, yb + hb + 2.5, "(b) Counterfactual training", ha="left", w="bold", size=9.5)
rect(1, yb, 105, hb, fc="none", ec=LINE, lw=0.7, ls=(0, (4, 2)), z=1)
s2 = 30
image(x, 4, yb + 12, s2, regions=(2,)); txt(4 + s2 / 2, yb + 8.5, "$x$")
image(x_cf, 42, yb + 12, s2, regions=(2,)); txt(42 + s2 / 2, yb + 8.5, "$T_r x$ (region blurred)")
arr((4 + s2 + 1, yb + 12 + s2 / 2), (42 - 1, yb + 12 + s2 / 2)); txt(4 + s2 + 4, yb + 12 + s2 / 2 + 3, "$T_r$")
dx = 82; txt(dx + 10, yb + hb - 5, "logit drop $\\Delta_c^{(r)}$", w="bold")
bars(dx, yb + hb - 12, ["RL", "LL", "CM"], drop, 7.6, 14)
txt(53, yb + 3.5, "losses: $\\Delta_c^{(r)}\\geq m\\,\\mathrm{sg}(g_{c,r})$ if $y_c=1$;  $\\Delta_c^{(r)}\\approx 0$ if $g_{c,r}<\\tau$  (sg: gate held fixed)", size=8)
arr((qx + ew / 2, yb + hb), (qx + ew / 2, ys_[-1] - eh / 2 - 0.4), col=INK, lw=0.8, ls=(0, (4, 2)))

# ---------------- (c) deferral
xc = 110
txt(xc, yb + hb + 2.5, "(c) Conformal deferral", ha="left", w="bold", size=9.5)
rect(xc, yb, 69, hb, fc="none", ec=LINE, lw=0.7, z=1)
txt(xc + 34.5, yb + hb - 7, "one threshold per label, set on\na calibration set:", col=INK)
txt(xc + 34.5, yb + hb - 15.5, "$\\Pr(\\mathrm{missed}\\mid y_c=1)\\leq\\alpha$")
cw = 20.5
for i, (lab, sub) in enumerate([("Predict", "one class"), ("Review", "both classes"), ("Abstain", "none / conflict")]):
    x0 = xc + 2.5 + i * (cw + 1.5); rect(x0, yb + 12, cw, 12, fc="white", ec=[C["CM"], "#B08A2E", "#B04A4A"][i], lw=1.1)
    txt(x0 + cw / 2, yb + 20.5, lab, w="bold"); txt(x0 + cw / 2, yb + 15.5, sub, size=7.8, col=GREY)
arr((xc + 34.5, yb + hb - 20), (xc + 34.5, yb + 24.6))
txt(xc + 34.5, yb + 5, f"Cardiomegaly: $\\hat p$ = {prob:.2f}, Predict", col=INK)
arr((bx + 12, yA - 0.8), (bx + 12, yb + hb + 0.2))

for ext in ["pdf", "svg"]:
    fig.savefig(f"{OUT}.{ext}")
fig.savefig(f"{OUT}.png", dpi=600); fig.savefig(f"{OUT}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
print("gate", gate.round(3), "drop", drop.round(3), "p", round(prob, 3))
