"""Publication vector diagrams for TRACE-MoE (Fig. 1, 3, 4). Outputs PDF, SVG, EPS and 600-dpi PNG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, FancyArrowPatch, Polygon, Arc
import numpy as np
import sys; sys.path.insert(0,"analysis")
import realimg as RI
X = RI.load()
MASK, XCF = RI.counterfactual(X, 0)
PART = RI.partition_contour(X)
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8.2, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
OUT = "figures/"
# palette (one hue per role)
C = dict(enc="#000000", encL="#FFFFFF", G="#000000", GL="#FFFFFF", RL="#000000", RLL="#FFFFFF",
         LL="#000000", LLL="#FFFFFF", CM="#000000", CML="#FFFFFF", gate="#000000", gateL="#F2F2F2",
         cf="#000000", cfL="#FFFFFF", unc="#000000", uncL="#FFFFFF", cp="#000000", cpL="#FFFFFF",
         pred="#FFFFFF", rev="#FFFFFF", abst="#FFFFFF", ink="#000000", mute="#333333")

def box(ax, x, y, w, h, fc, ec, title=None, body=None, tsize=8.2, bsize=7.8, lw=0.8, ls="-", r=0.0, tcolor=None, va_title=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    if title and body:
        ty = va_title if va_title is not None else y + h - 1.6
        ax.text(x + w / 2, ty, title, ha="center", va="top", fontsize=tsize, weight="bold", color=tcolor or ec, zorder=3)
        ax.text(x + w / 2, (y + ty - 2.2) / 2 + 0.3, body, ha="center", va="center", fontsize=bsize, color=C["ink"], zorder=3, linespacing=1.35)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, weight="bold", color=tcolor or ec, zorder=3, linespacing=1.3)
    return p

def arrow(ax, p0, p1, color=C["ink"], lw=0.8, ls="-", cs="arc3", ms=8):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, connectionstyle=cs, zorder=1.5,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)

def poly(ax, pts, color=C["ink"], lw=0.8, ls="-", head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] if head else xs, ys[:-1] if head else ys, color=color, lw=lw, ls=ls, zorder=1.5, solid_capstyle="butt")
    if head:
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw)

def badge(ax, x, y, n, color):
    return
    ax.add_patch(Ellipse((x, y), 3.0, 3.0*ax.get_data_ratio()*0+3.0, fc=color, ec="white", lw=0.8, zorder=4))
    ax.text(x, y - 0.05, str(n), ha="center", va="center", color="white", fontsize=6.8, weight="bold", zorder=5)

def chest(ax, cx, cy, s=1.0, tint=None, blur=None, show_mask=None):
    """Stylised frontal radiograph (vector). tint: dict region->colour; blur: region blurred; show_mask: region drawn as mask."""
    W, H = 14 * s, 16 * s
    if show_mask is None:
        ax.add_patch(FancyBboxPatch((cx - W / 2, cy - H / 2), W, H, boxstyle=f"round,pad=0,rounding_size={0.8*s}", fc="#141414", ec="#141414", lw=0.6, zorder=2))
    else:
        ax.add_patch(FancyBboxPatch((cx - W / 2, cy - H / 2), W, H, boxstyle=f"round,pad=0,rounding_size={0.8*s}", fc="black", ec="#141414", lw=0.6, zorder=2))
    # lungs: image-left = patient right (RL)
    rl = dict(xy=(cx - 3.3 * s, cy + 0.6 * s), width=5.2 * s, height=11.0 * s, angle=4)
    ll = dict(xy=(cx + 3.3 * s, cy + 0.6 * s), width=5.0 * s, height=10.6 * s, angle=-4)
    hrt = dict(xy=(cx + 1.0 * s, cy - 2.6 * s), width=6.2 * s, height=5.2 * s, angle=-12)
    if show_mask is not None:
        reg = {"RL": rl, "LL": ll, "CM": hrt}[show_mask]
        for k, a in zip(range(6), np.linspace(0.18, 1.0, 6)):
            f = 1.35 - 0.07 * k
            ax.add_patch(Ellipse(reg["xy"], reg["width"] * f, reg["height"] * f, angle=reg["angle"], fc="white", ec="none", alpha=a * 0.35, zorder=3))
        ax.add_patch(Ellipse(**reg, fc="white", ec="none", alpha=0.95, zorder=3))
        return
    lung_fc = "#5B5B5B"
    for name, e in (("RL", rl), ("LL", ll)):
        fc = lung_fc
        ax.add_patch(Ellipse(**e, fc=fc, ec="#8A8A8A", lw=0.4, zorder=3))
        if tint and name in tint:
            ax.add_patch(Ellipse(**e, fc=tint[name], ec=tint[name], lw=1.0, alpha=0.55, zorder=3.2))
    # ribs
    for k in range(6):
        yy = cy + 4.8 * s - k * 1.75 * s
        for sgn in (-1, 1):
            ax.add_patch(Arc((cx + sgn * 3.3 * s, yy), 6.4 * s, 2.0 * s, angle=0, theta1=20 if sgn > 0 else 0, theta2=180 if sgn > 0 else 160,
                             color="#9C9C9C", lw=0.45, zorder=3.3, alpha=0.8))
    # spine + heart + clavicles + diaphragm
    ax.add_patch(Rectangle((cx - 0.55 * s, cy - 7.6 * s), 1.1 * s, 14.6 * s, fc="#B9B9B9", ec="none", zorder=3.4, alpha=0.85))
    ax.add_patch(Ellipse(**hrt, fc="#D2D2D2", ec="none", alpha=0.92, zorder=3.5))
    if tint and "CM" in tint:
        ax.add_patch(Ellipse(**hrt, fc=tint["CM"], ec=tint["CM"], lw=1.0, alpha=0.6, zorder=3.6))
    for sgn in (-1, 1):
        ax.plot([cx + sgn * 0.6 * s, cx + sgn * 5.6 * s], [cy + 6.2 * s, cy + 6.9 * s], color="#CFCFCF", lw=1.3 * s, zorder=3.6, solid_capstyle="round")
    ax.add_patch(Rectangle((cx - W / 2, cy - H / 2), W, 2.2 * s, fc="#E3E3E3", ec="none", zorder=3.7, alpha=0.95))
    if blur:
        e = {"RL": rl, "LL": ll, "CM": hrt}[blur]
        for k, a in enumerate(np.linspace(0.25, 0.85, 5)):
            f = 1.25 - 0.06 * k
            ax.add_patch(Ellipse(e["xy"], e["width"] * f, e["height"] * f, angle=e["angle"], fc="#7A7A7A", ec="none", alpha=a * 0.5, zorder=3.9))
    ax.text(cx - W / 2 + 0.6 * s, cy + H / 2 - 0.7 * s, "R", color="white", fontsize=5.5 * s, weight="bold", va="top", zorder=4)


def img(ax, arr, cx, cy, size, cmap="gray", border="#333333"):
    ext = (cx - size / 2, cx + size / 2, cy - size / 2, cy + size / 2)
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=1, extent=ext, zorder=3, interpolation="lanczos", aspect="auto")
    ax.add_patch(Rectangle((ext[0], ext[2]), size, size, fc="none", ec=border, lw=0.6, zorder=4))

def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT + name + "." + ext, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT + name + ".png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

# ---------------- Fig. 1: architecture ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.48, 4.25)); ax.set_xlim(0, 176); ax.set_ylim(0, 100); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    # input
    img(ax, PART, 10.5, 70.5, 16)
    Pr = np.stack([RI.upsample(p) for p in RI.prior()])
    ext = (10.5 - 8, 10.5 + 8, 70.5 - 8, 70.5 + 8)
    for r, lab in zip(range(3), ("RL", "LL", "CM")):
        ax.contour(Pr[r], levels=[0.5], colors="white", linewidths=0.7, linestyles="--", extent=ext, origin="upper", zorder=4)
    for (u, v), lab in zip(((0.30, 0.30), (0.70, 0.30), (0.52, 0.72)), ("RL", "LL", "CM")):
        ax.text(ext[0] + 16 * u, ext[3] - 16 * v, lab, color="white", fontsize=5.5, weight="bold", ha="center", va="center", zorder=5)
    ax.text(10.5, 61.2, "Frontal CXR  $x$\n(+ metadata $m$)", ha="center", va="top", fontsize=7, color=C["ink"])
    # encoder (trapezoid)
    ax.add_patch(Polygon([[22, 81], [37, 76], [37, 64], [22, 59]], closed=True, fc=C["encL"], ec=C["enc"], lw=1.2, zorder=2))
    ax.text(29.5, 72.6, "Shared\nencoder", ha="center", va="center", fontsize=7.4, weight="bold", color=C["enc"], zorder=3)
    ax.text(29.5, 66.0, "ConvNeXt-T\n$F$: 768×8×8", ha="center", va="center", fontsize=6.4, color=C["ink"], zorder=3)
    arrow(ax, (19.5, 70), (22, 70))
    # (1) decomposition panel
    box(ax, 40, 51, 34, 41, "#FFFFFF", "#000000", lw=0.9)
    ax.text(57, 90.3, "Anatomy-conditioned\nevidence decomposition", ha="center", va="top", fontsize=7.4, weight="bold", color=C["ink"])
    badge(ax, 41.5, 92, 1, C["enc"])
    rows = [("Global  $f_G$ (GeM)", C["G"], C["GL"]), ("Right lung  $f_{RL}$", C["RL"], C["RLL"]),
            ("Left lung  $f_{LL}$", C["LL"], C["LLL"]), ("Cardio-mediast.  $f_{CM}$", C["CM"], C["CML"])]
    ys = [74, 66.5, 59, 51.5]
    for (t, ec, fc), y in zip(rows, ys):
        box(ax, 42.5, y + 1.0, 29, 5.6, fc, ec, t, tsize=6.9, tcolor=ec, r=0.5, lw=1.0)
    arrow(ax, (37, 70), (40, 70))
    # experts panel
    box(ax, 77, 51, 26, 41, "#FFFFFF", "#000000", lw=0.9)
    ax.text(90, 90.3, "Region experts", ha="center", va="top", fontsize=7.4, weight="bold", color=C["ink"])
    ax.text(90, 85.6, "+ asymmetry token $a$", ha="center", va="top", fontsize=6.5, style="italic", color=C["mute"])
    ex = [("$\\mathcal{E}_G$", C["G"], C["GL"]), ("$\\mathcal{E}_L$ (shared)", C["RL"], C["RLL"]),
          ("$\\mathcal{E}_L$ (shared)", C["LL"], C["LLL"]), ("$\\mathcal{E}_C$", C["CM"], C["CML"])]
    for (t, ec, fc), y in zip(ex, ys):
        box(ax, 79.5, y + 1.0, 21, 5.6, fc, ec, t, tsize=7.0, tcolor=ec, r=0.5, lw=1.0)
        arrow(ax, (71.5, y + 3.8), (79.5, y + 3.8), color=ec, lw=0.9, ms=6)
    # (4) arbitration
    box(ax, 107, 59, 38, 33, C["gateL"], C["gate"], lw=1.2)
    badge(ax, 108.5, 92, 4, C["gate"])
    ax.text(127, 90.3, "Finding-specific\nevidence arbitration", ha="center", va="top", fontsize=7.4, weight="bold", color=C["gate"])
    ax.text(127, 76.5, "$g_{c,k}=\\mathrm{softmax}_k\\,(\\mathrm{MLP}_{c,k}$\n$+\\,\\log R_{c,k}+\\beta\\log\\hat{s}_k)$", ha="center", va="center", fontsize=7.0, color=C["ink"], linespacing=1.5)
    ax.text(127, 66.2, "$z_c=\\sum_k\\, g_{c,k}\\, z_{k,c}$", ha="center", va="center", fontsize=7.4, color=C["ink"])
    ax.text(127, 61.4, "11 findings × 4 experts", ha="center", va="center", fontsize=6.3, color=C["mute"])
    for y, col in zip(ys, (C["G"], C["RL"], C["LL"], C["CM"])):
        arrow(ax, (100.5, y + 3.8), (107, 75.5 + (y - 63) * 0.18), color=col, lw=0.9, ms=6)
    # (6) calibration & uncertainty
    box(ax, 149, 59, 25, 33, C["uncL"], C["unc"], lw=1.2)
    badge(ax, 150.5, 92, 6, C["unc"])
    ax.text(162.5, 90.3, "Calibration &\nuncertainty", ha="center", va="top", fontsize=7.4, weight="bold", color="#000000")
    ax.text(162.5, 72.0, "per-class $T_c$\nMC dropout (20)\n\naleatoric\nepistemic\nexpert conflict", ha="center", va="center", fontsize=6.6, color=C["ink"], linespacing=1.35)
    arrow(ax, (145, 75.5), (149, 75.5))
    # (7) conformal triage
    box(ax, 122, 4, 52, 42, C["cpL"], C["cp"], lw=1.2)
    badge(ax, 123.5, 46, 7, C["cp"])
    ax.text(148, 44.3, "Conformal triage (per finding)", ha="center", va="top", fontsize=7.4, weight="bold", color=C["cp"])
    ax.text(148, 36.6, "$\\mathcal{C}_c(x)=\\{v: s_c(x,v)\\leq\\hat{q}_{c,v}\\}$", ha="center", va="center", fontsize=7.2, color=C["ink"])
    ax.text(148, 31.0, "$\\Pr(1\\in\\mathcal{C}_c\\mid y_c=1)\\geq 1-\\alpha=0.90$", ha="center", va="center", fontsize=7.0, color=C["ink"])
    for i, (t, sub, col) in enumerate((("Predict", "{0} or {1}", C["pred"]), ("Review", "{0, 1}", C["rev"]), ("Abstain", "$\\emptyset$ or high\nconflict", C["abst"]))):
        x0 = 124.5 + i * 16.5
        box(ax, x0, 7, 15, 18, "#FFFFFF", "#000000", lw=0.8)
        ax.text(x0 + 7.5, 20.5, t, ha="center", va="center", fontsize=7.4, weight="bold", color="black", zorder=4)
        ax.text(x0 + 7.5, 12.5, sub, ha="center", va="center", fontsize=6.4, color="black", zorder=4, linespacing=1.25)
    poly(ax, [(161.5, 59), (161.5, 46)], color=C["ink"])
    # (2) stability, (3) prior, (5) counterfactual
    box(ax, 40, 4, 34, 38, "#FFFFFF", C["enc"], lw=1.0)
    badge(ax, 41.5, 42, 2, C["enc"])
    ax.text(57, 40.3, "Evidence stability", ha="center", va="top", fontsize=7.4, weight="bold", color=C["enc"])
    ax.text(57, 21.5, "two augmented views\n→ cosine target $s_k$\n\namortised head $\\hat{s}_k$\n(one pass at test time)", ha="center", va="center", fontsize=6.6, color=C["ink"], linespacing=1.4)
    box(ax, 77, 4, 40, 38, "#FFFFFF", C["gate"], lw=1.0)
    badge(ax, 78.5, 42, 3, C["gate"])
    ax.text(97, 40.3, "Clinical relevance prior", ha="center", va="top", fontsize=7.4, weight="bold", color=C["gate"])
    # mini heat-map of R0 groups
    R0 = np.array([[.20, .05, .05, .70], [.20, .35, .35, .10], [.25, .32, .32, .11], [.40, .25, .25, .10], [.70, .10, .10, .10]])
    gl = ["Cardio-med.", "Pleural", "Focal", "Diffuse", "Global"]
    cm = matplotlib.colormaps["Greys"]
    for i in range(5):
        ax.text(91.2, 31.3 - i * 4.2, gl[i], ha="right", va="center", fontsize=5.8, color=C["ink"])
        for j in range(4):
            v = R0[i, j]
            ax.add_patch(Rectangle((92 + j * 5.2, 29.3 - i * 4.2), 5.0, 4.0, fc=cm(0.12 + 0.85 * v / 0.7), ec="white", lw=0.5, zorder=3))
            ax.text(94.5 + j * 5.2, 31.3 - i * 4.2, f"{v:.2f}", ha="center", va="center", fontsize=4.9, color="white" if v > 0.45 else C["ink"], zorder=4)
    for j, t in enumerate(("G", "RL", "LL", "CM")):
        ax.text(94.5 + j * 5.2, 34.6, t, ha="center", va="center", fontsize=5.8, weight="bold", color="black")
    ax.text(97, 6.6, "$R^0$ (11×4) → learned $R$, KL-anchored", ha="center", va="center", fontsize=6.3, color=C["ink"])
    box(ax, 2, 4, 34, 38, C["cfL"], C["cf"], lw=1.2, ls=(0, (4, 2)))
    badge(ax, 3.5, 42, 5, C["cf"])
    ax.text(19, 40.3, "Counterfactual evidence\nconsistency", ha="center", va="top", fontsize=7.4, weight="bold", color="#000000")
    ax.text(19, 30.2, "training only", ha="center", va="center", fontsize=6.4, style="italic", color="#000000")
    img(ax, XCF, 10.5, 17.5, 11)
    ax.text(26.5, 17.5, "blur region $r$\n→ logit drop $\\Delta$\n\nnecessity +\ninvariance", ha="center", va="center", fontsize=6.3, color=C["ink"], linespacing=1.35)
    # connectors
    poly(ax, [(57, 51), (57, 42)], color=C["enc"])          # decomposition -> stability
    poly(ax, [(74, 23), (76, 23), (76, 46), (113, 46), (113, 59)], color=C["enc"], lw=1.0)   # stability -> gate (s_hat)
    ax.text(100, 43.4, "$\\hat{s}_k$", fontsize=6.8, color=C["enc"], ha="center")
    poly(ax, [(117, 23), (119, 23), (119, 54), (127, 54), (127, 59)], color=C["gate"], lw=1.0)  # prior -> gate
    ax.text(121.5, 55.6, "$R$", fontsize=6.8, color=C["gate"], ha="center")
    poly(ax, [(19, 42), (19, 47.5), (138, 47.5), (138, 59)], color=C["cf"], lw=1.1, ls=(0, (4, 2)))
    ax.text(60, 49.0, "aligns gate weights with region effects", fontsize=6.3, style="italic", color="#000000", ha="left")
    # legend strip
    save(fig, "Fig1_architecture")

# ---------------- Fig. 3: counterfactual consistency ----------------
def fig3():
    fig, ax = plt.subplots(figsize=(7.48, 3.0)); ax.set_xlim(0, 176); ax.set_ylim(0, 70); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    cy = 54
    img(ax, X, 12, cy, 17)
    ax.text(12, 63.4, "Input $x$", ha="center", va="bottom", fontsize=7.6, weight="bold")
    img(ax, MASK, 42, cy, 17)
    ax.text(42, 63.4, "Region mask $M_{RL}$", ha="center", va="bottom", fontsize=7.6, weight="bold")
    img(ax, XCF, 72, cy, 17)
    ax.text(72, 63.4, "Counterfactual $x^{(-RL)}$", ha="center", va="bottom", fontsize=7.6, weight="bold")
    arrow(ax, (20, cy), (34, cy)); arrow(ax, (50, cy), (64, cy))
    ax.text(42, 41.0, "$x^{(-r)}=(1-M_r)\\odot x+M_r\\odot\\mathcal{B}(x)$", ha="center", va="center", fontsize=7.4)
    box(ax, 88, 45, 34, 18, C["encL"], C["enc"], "Same network", "$z(x)$  and  $z(x^{(-r)})$", va_title=60.2)
    box(ax, 128, 45, 46, 18, C["gateL"], C["gate"], "Logit drop per finding", "$\\Delta_c^{(r)}=z_c(x)-z_c(x^{(-r)})$", va_title=60.2)
    arrow(ax, (80, cy), (88, cy)); arrow(ax, (122, cy), (128, cy))
    # bottom row
    box(ax, 2, 3, 60, 24, C["cfL"], C["cf"], "Necessity (positive findings)",
        "$\\mathcal{L}_{nec}=\\mathrm{mean}\\;\\max(0,\\;\\delta\\, g_{c,r}-\\Delta_c^{(r)})$\nhigh gate weight → large drop", va_title=24.5)
    box(ax, 68, 3, 40, 24, "#FFFFFF", C["mute"], "Gate weight $g_{c,r}$", "frozen (stop-gradient)", va_title=24.5)
    box(ax, 114, 3, 60, 24, C["RLL"], C["RL"], "Invariance  ($g_{c,r}<0.1$)",
        "$\\mathcal{L}_{inv}=\\mathrm{mean}\\;\\mathrm{SmoothL1}(\\Delta_c^{(r)})$\nlow gate weight → no drop", va_title=24.5)
    arrow(ax, (68, 15), (62, 15), color=C["mute"]); arrow(ax, (108, 15), (114, 15), color=C["mute"])
    poly(ax, [(151, 45), (151, 36), (32, 36), (32, 27)], color=C["cf"])
    poly(ax, [(151, 36), (151, 27)], color=C["RL"])
    ax.text(91, 37.6, "one region $r$ per image per step, from epoch 2", ha="center", va="bottom", fontsize=6.8, style="italic", color=C["mute"])
    save(fig, "Fig3_counterfactual")

# ---------------- Fig. 4: conformal triage ----------------
def fig4():
    fig, ax = plt.subplots(figsize=(7.48, 3.4)); ax.set_xlim(0, 176); ax.set_ylim(0, 80); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    box(ax, 2, 52, 40, 22, C["uncL"], C["unc"], "Calibrated output", "$\\bar{p}_c$  ($T_c$, 20 MC samples)", va_title=70.8, tcolor="#000000")
    box(ax, 2, 26, 40, 20, C["uncL"], C["unc"], "Uncertainty", "$U_c^{epi}$,  $U_c^{conf}$", va_title=42.8, tcolor="#000000")
    box(ax, 50, 26, 40, 20, C["gateL"], C["gate"], "Evidence scale", "$\\sigma_c=\\exp(\\lambda\\,\\bar{u}/2)$\n$\\lambda$ chosen on validation\n(selected $\\lambda=0$ in all seeds)", va_title=42.8, bsize=6.5)
    ax.text(70, 21.0, "$\\bar{u}=U^{epi}/\\mu_{epi}+U^{conf}/\\mu_{conf}$", ha="center", va="center", fontsize=7.0)
    box(ax, 98, 52, 36, 22, C["cpL"], C["cp"], "Scores", "$s_c(x,1)=(1-\\bar{p}_c)/\\sigma_c$\n$s_c(x,0)=\\bar{p}_c/\\sigma_c$", va_title=70.8)
    box(ax, 98, 26, 36, 20, "#FFFFFF", "#000000", "Calibration set (463)", "$\\hat{q}_{c,1}$ from positives only\n$\\hat{q}_{c,0}$ from negatives only", va_title=42.8)
    box(ax, 140, 47, 34, 32, C["cpL"], C["cp"], "Prediction set", "$\\mathcal{C}_c(x)=\\{v: s_c(x,v)\\leq\\hat{q}_{c,v}\\}$\n\n$\\Pr(1\\in\\mathcal{C}_c\\mid y_c=1)\\geq 0.90$", va_title=75.8, bsize=6.6)
    arrow(ax, (42, 63), (98, 63)); arrow(ax, (42, 36), (50, 36), color=C["unc"])
    poly(ax, [(90, 36), (94, 36), (94, 58), (98, 58)], color=C["gate"])
    arrow(ax, (134, 63), (140, 63), color=C["cp"]); poly(ax, [(134, 36), (137, 36), (137, 55), (140, 55)], color="#000000")
    for i, (t, sub, col) in enumerate((("Predict", "{0} or {1}", C["pred"]), ("Review", "{0, 1}", C["rev"]), ("Abstain", "$\\emptyset$, or high\nconflict", C["abst"]))):
        x0 = 140.5 + i * 11.4
        box(ax, x0, 2, 10.6, 17, "#FFFFFF", "#000000", lw=0.8)
        ax.text(x0 + 5.3, 14.6, t, ha="center", va="center", fontsize=6.6, weight="bold", color="black", zorder=4)
        ax.text(x0 + 5.3, 7.4, sub, ha="center", va="center", fontsize=5.4, color="black", zorder=4, linespacing=1.2)
    ax.plot([145.8, 168.6], [23.5, 23.5], color=C["ink"], lw=1.0, zorder=1)
    ax.plot([157, 157], [47, 23.5], color=C["ink"], lw=1.0, zorder=1)
    for i in range(3):
        arrow(ax, (145.8 + i * 11.4, 23.5), (145.8 + i * 11.4, 19), lw=1.0)
    ax.text(70, 8.0, "Abstain is also forced when expert conflict exceeds\nthe 98th percentile of the calibration set.", ha="center", va="center", fontsize=6.8, style="italic", color="black")
    save(fig, "Fig4_conformal_triage")

fig1(); fig3(); fig4()
