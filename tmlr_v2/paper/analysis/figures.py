"""Every figure in the paper, generated from saved results.
Usage: python -I figures.py <inputs_dir>  -> writes PDFs into ../figures/"""
import json, os, sys, ast
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import LogNorm

IN = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)
F = json.load(open(os.path.join(HERE, "facts.json")))
SF = json.load(open(os.path.join(HERE, "seedfacts.json")))
AUD = json.load(open(os.path.join(HERE, "audit.json")))["solver"]
FLP = json.load(open(os.path.join(HERE, "flops.json")))
FLP["bounded_cons_nca"] = FLP["pi_nca"]                  # the projection adds O(1) work per cell
FLP["bounded_multiscale_nca"] = FLP["multiscale_flux_nca"]
R48 = os.path.join(IN, "results/results")

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "mathtext.fontset": "cm", "font.serif": ["DejaVu Serif"]})
# Okabe-Ito palette (colour-blind safe)
C = dict(flux="#0072B2", fluxlight="#56B4E9", free="#D55E00", global_="#009E73", grey="#7f7f7f",
         amber="#E69F00", purple="#CC79A7", black="#000000", yellow="#F0E442")

PDES = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard", "allen_cahn",
        "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]
PN = dict(heat="Heat", adv_diff="Adv.–diff.", shallow_water="Shallow water", wave="Wave",
          cahn_hilliard="Cahn–Hilliard", allen_cahn="Allen–Cahn", navier_stokes="Navier–Stokes",
          gray_scott="Gray–Scott", nagumo="Nagumo", fitzhugh_nagumo="FitzHugh–Nagumo")
CONS = {"heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard"}
AN = dict(pi_nca="PI-NCA", mc_flux_nca="MC-PI-NCA", bounded_cons_nca="PI-NCA+B",
          multiscale_flux_nca="MS-PI-NCA", bounded_multiscale_nca="MS-PI-NCA+B",
          spectral_flux_nca="SF-PI-NCA", plain_nca="NCA", fno="FNO", fno_small="FNO-S",
          resnet="ResNet", resnet_iso="ResNet-S", unet="U-Net", unet_iso="U-Net-S", identity="Identity",
          fno_flux="FNO+flux", resnet_iso_flux="ResNet-S+flux", unet_iso_flux="U-Net-S+flux",
          finn="FINN-style", finn_src="FINN-style+src", pi_nca_lumped="PI-NCA (lumped)")
ORDER = ["pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca",
         "spectral_flux_nca", "plain_nca", "resnet_iso", "unet_iso", "fno_small", "resnet", "unet", "fno", "identity"]
FLUX = {"pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca", "spectral_flux_nca",
        "fno_flux", "resnet_iso_flux", "unet_iso_flux", "finn", "pi_nca_lumped"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    os.makedirs(os.path.join(HERE, "preview"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "preview", name.replace(".pdf", ".png")), bbox_inches="tight", dpi=130)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Fig 1: method schematic
def fig_method():
    arrow = dict(arrowstyle="-|>", lw=0.9, color="#333", shrinkA=0, shrinkB=0, mutation_scale=9)
    fig = plt.figure(figsize=(7.0, 3.3))

    # ---- (a) the update rule
    ax = fig.add_axes([0.0, 0.50, 1.0, 0.50]); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    ax.text(0.5, 28, "(a) PI-NCA update", fontsize=8.5, weight="bold", va="center")
    W, Y0, H, G = 14.6, 11.0, 10.0, 3.0          # box width, bottom, height, gap
    xs = [0.5 + i * (W + G) for i in range(5)]
    boxes = ["state $s_t$\n$H\\times W\\times C$", "perceive\n$3\\times3$ circular conv",
             "per-cell MLP\n$1\\times1$ convs + ReLU", "flux head\n$2C$ outputs, zero init",
             "periodic discrete\ndivergence $D_h$"]
    cols = ["#eeeeee", "#d6e6f5", "#e6dcf0", "#fbe3c8", "#d5ecd9"]
    for x, t, col in zip(xs, boxes, cols):
        ax.add_patch(FancyBboxPatch((x, Y0), W, H, boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec="#444", lw=0.8))
        ax.text(x + W / 2, Y0 + H / 2, t, ha="center", va="center", fontsize=6.6, linespacing=1.25)
    yc = Y0 + H / 2
    for x in xs[:-1]:
        ax.annotate("", xy=(x + W + G, yc), xytext=(x + W, yc), arrowprops=arrow)
    ax.text(xs[3] + W + G / 2, yc + 1.3, "$F$", ha="center", va="bottom", fontsize=8, color="#8a5a00")
    cx_, r_ = xs[4] + W + 3.6, 1.6                # summation node
    ax.add_patch(plt.Circle((cx_, yc), r_, fc="white", ec="#444", lw=0.8))
    ax.text(cx_, yc, "+", ha="center", va="center", fontsize=10)
    ax.annotate("", xy=(cx_ - r_, yc), xytext=(xs[4] + W, yc), arrowprops=arrow)
    ax.annotate("", xy=(cx_ + r_ + 3.5, yc), xytext=(cx_ + r_, yc), arrowprops=arrow)
    ax.text(cx_ + r_ + 4.0, yc, "$s_{t+1}$", va="center", fontsize=8.5)
    ys = Y0 - 4.5                                 # skip connection runs below the boxes
    ax.plot([xs[0] + W / 2, xs[0] + W / 2, cx_], [Y0, ys, ys], color="#444", lw=0.8)
    ax.annotate("", xy=(cx_, yc - r_), xytext=(cx_, ys), arrowprops=arrow)
    ax.text((xs[0] + cx_) / 2, ys - 1.2, "skip connection: $s_{t+1}=s_t+D_hF$  (identity at initialisation)",
            ha="center", va="top", fontsize=7, color="#333")

    # ---- (b) telescoping on a periodic row of cells
    bx = fig.add_axes([0.0, 0.0, 0.50, 0.44]); bx.axis("off"); bx.set_xlim(0, 10.5); bx.set_ylim(-2.2, 2.0)
    bx.text(0.05, 1.75, "(b) every flux leaves one cell and enters its neighbour", fontsize=7.8, va="center")
    cw, step = 1.2, 1.9
    for k in range(5):
        x = 0.6 + step * k
        bx.add_patch(Rectangle((x, -0.45), cw, 0.9, fc="#f3f3f3", ec="#444", lw=0.7))
        bx.text(x + cw / 2, 0, f"$s_{k+1}$", ha="center", va="center", fontsize=7.5)
        if k < 4:
            a0, a1 = x + cw + 0.08, x + step - 0.08
            bx.annotate("", xy=(a1, 0.0), xytext=(a0, 0.0), arrowprops=dict(arrow, color=C["flux"]))
            bx.text((a0 + a1) / 2, 0.22, f"$F_{k+1}$", ha="center", va="bottom", fontsize=7, color=C["flux"])
    xl, xr = 0.6 + cw / 2, 0.6 + step * 4 + cw / 2
    bx.plot([xr, xr, xl], [-0.45, -1.15, -1.15], color=C["flux"], lw=0.9)
    bx.annotate("", xy=(xl, -0.47), xytext=(xl, -1.15), arrowprops=dict(arrow, color=C["flux"]))
    bx.text((xl + xr) / 2, -1.27, "$F_5$ wraps around the periodic boundary", ha="center", va="top", fontsize=7, color=C["flux"])
    bx.text((xl + xr) / 2, -1.85, "$\\sum_i\\,(D_hF)_i=\\sum_k F_k-\\sum_k F_k=0$ for any network output",
            ha="center", va="top", fontsize=7)

    # ---- (c) headroom projection
    cxa = fig.add_axes([0.585, 0.07, 0.26, 0.27])
    s = np.array([0.95, 1.0, 0.3, -0.2, 1.0, 0.6]); hi = 1.0
    d = 0.5; r = hi - s; lam = min(d / r.sum(), 1); s2 = s + lam * r
    xs_ = np.arange(len(s))
    cxa.bar(xs_ - 0.19, s + 1, 0.36, bottom=-1, color="#bbbbbb", label="after clip")
    cxa.bar(xs_ + 0.19, s2 + 1, 0.36, bottom=-1, color=C["flux"], label="after headroom\nprojection")
    cxa.axhline(hi, color=C["free"], lw=0.9, ls="--", label="upper bound $h$")
    cxa.set_ylim(-1, 1.12); cxa.set_xlim(-0.6, 5.6); cxa.set_yticks([-1, 0, 1]); cxa.grid(False)
    cxa.set_xticks(xs_); cxa.set_xticklabels([f"{i+1}" for i in xs_], fontsize=6.5); cxa.set_xlabel("cell", fontsize=7, labelpad=1)
    cxa.set_ylabel("state", fontsize=7, labelpad=1)
    cxa.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=6.5, handlelength=1.4)
    fig.text(0.535, 0.415, "(c) bound projection: the deficit is returned in proportion\n      to each cell's headroom; cells on the bound do not move",
             fontsize=7.8, va="center")
    save(fig, "fig_method.pdf")


# ---------------------------------------------------------------- Fig 2: regime map (normalised error)
def fig_regime():
    M = F["matrix48"]
    archs = [a for a in ORDER]
    E = np.array([[M[p][a]["mean"] for p in PDES] for a in archs])
    best = E.min(0, keepdims=True)
    R = E / best
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    im = ax.imshow(R, cmap="viridis_r", norm=LogNorm(vmin=1, vmax=100), aspect="auto")
    for i in range(len(archs)):
        for j in range(len(PDES)):
            v = R[i, j]; rk = M[PDES[j]][archs[i]]["rank"]
            txt = "1" if rk == 1 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.3,
                    color="white" if v > 6 else "black", weight="bold" if rk <= 2 else "normal")
    ax.set_yticks(range(len(archs))); ax.set_yticklabels([AN[a] for a in archs])
    ax.set_xticks(range(len(PDES))); ax.set_xticklabels([PN[p] for p in PDES], rotation=30, ha="right")
    for t, p in zip(ax.get_xticklabels(), PDES):
        t.set_color(C["flux"] if p in CONS else C["free"])
    ax.axhline(5.5, color="white", lw=1.5); ax.axhline(12.5, color="white", lw=1.5)
    ax.axvline(4.5, color="white", lw=1.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label("error / best error on that PDE")
    ax.set_title("Relative error of every model on every phenomenon (48$^2$, 5 seeds, 40 paired ICs per cell)", loc="left")
    save(fig, "fig_regime_map.pdf")


# ---------------------------------------------------------------- Fig 3: PI-NCA vs NCA
def fig_vs_nca():
    rows = {r["pde"]: r for r in SF["vsnca"]}
    order = sorted(PDES, key=lambda p: -rows[p]["ratio"])
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    for i, p in enumerate(order):
        r = rows[p]; lo, hi = r["ratio_ci"]
        col = C["flux"] if lo > 1 else (C["free"] if hi < 1 else C["grey"])
        ax.bar(i, r["ratio"], color=col, width=0.62, alpha=0.35, zorder=1)
        ax.errorbar(i, r["ratio"], yerr=[[r["ratio"] - lo], [hi - r["ratio"]]], color=col, capsize=3, lw=1.2, zorder=3)
        per = np.array(r["seeds_b"]) / np.array(r["seeds_a"])
        ax.scatter(i + np.linspace(-0.18, 0.18, len(per)), per, s=9, color=col, edgecolor="white", lw=0.4, zorder=4)
        ax.text(i, max(hi, per.max()) * 1.25 if r["ratio"] > 1 else 1.25, f"{r['k']}/{r['n_seeds']}",
                ha="center", va="bottom", fontsize=6.5)
    ax.set_yscale("log"); ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([PN[p] for p in order], rotation=20, ha="right")
    ax.set_ylabel("NCA error / PI-NCA error"); ax.set_ylim(0.01, 80)
    ax.set_title("PI-NCA vs. standard NCA: pooled ratio, 95% seed-level CI, per-seed ratios (dots), seeds favouring PI-NCA",
                 loc="left", fontsize=8)
    save(fig, "fig_vs_nca.pdf")


def fig_source():
    """Does the reference's own change of total predict when the flux prior hurts?"""
    rows = {r["pde"]: r for r in SF["vsnca"]}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    floor = 2e-9
    lab = {"heat": (3e-7, 9), "adv_diff": (3e-7, 4.5), "shallow_water": (3e-7, 2.4), "wave": (3e-7, 1.45),
           "navier_stokes": (3e-7, 0.55), "cahn_hilliard": (4e-4, 3.0), "allen_cahn": (2e-5, 0.4),
           "gray_scott": (1.5e-2, 6.0), "fitzhugh_nagumo": (1e-4, 0.09), "nagumo": (1e-3, 0.03)}
    for p in PDES:
        s = max(max(AUD[p]["solver_rel_change_mean"]), floor); r = rows[p]; lo, hi = r["ratio_ci"]
        col = C["flux"] if p in CONS else C["free"]
        ax.errorbar(s, r["ratio"], yerr=[[r["ratio"] - lo], [hi - r["ratio"]]], fmt="o", ms=3.5, color=col, capsize=2, lw=0.9)
        ax.annotate(PN[p], (s, r["ratio"]), xytext=lab[p], textcoords="data", fontsize=6, color=col, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=col, shrinkA=0, shrinkB=2))
    ax.axhline(1, color="k", lw=0.7); ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvspan(1e-9, 1e-6, color=C["grey"], alpha=0.12, lw=0)
    ax.text(1.3e-9, 0.028, "round-off", fontsize=6, color="#555", va="bottom")
    ax.set_xlim(1e-9, 5); ax.set_ylim(0.02, 40)
    ax.set_xlabel("reference's change of total over 48 steps\n(fraction of $\\sum|s|$, max over fields)")
    ax.set_ylabel("NCA error / PI-NCA error")
    ax.set_title("Source strength vs. effect of the flux prior", fontsize=8, loc="left")
    save(fig, "fig_source.pdf")


# ---------------------------------------------------------------- Fig 4: accuracy vs parameters
LABELS = {"shallow_water": {"pi_nca": (6, -8), "mc_flux_nca": (6, 2), "fno": (-8, 5), "plain_nca": (4, 2)},
          "cahn_hilliard": {"bounded_cons_nca": (5, 2), "bounded_multiscale_nca": (5, -8), "resnet": (-10, -10), "fno": (-10, 5), "plain_nca": (5, 2)},
          "adv_diff": {"pi_nca": (-34, -9), "fno": (7, -6), "unet": (-12, 5), "plain_nca": (5, 2)},
          "heat": {"mc_flux_nca": (6, -3), "fno": (7, -6), "unet": (-30, 5), "plain_nca": (5, 0)}}


def fig_pareto():
    M = F["matrix48"]; H = F["headline48"]
    panels = [("shallow_water", M), ("cahn_hilliard", H), ("adv_diff", M), ("heat", H)]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6))
    axs = axs.ravel()
    for ax, (p, src) in zip(axs, panels):
        T = src[p]
        for a in ORDER:
            if a == "identity": continue
            t = T[a]; f = a in FLUX
            col = C["flux"] if f else (C["global_"] if a in ("fno", "fno_small") else C["free"])
            ax.scatter(FLP[a]["flops_per_cell"], t["mean"], s=22 if f else 18, marker="o" if f else "s",
                       facecolor=col if f else "white", edgecolor=col, lw=0.9, zorder=3)
            if a in LABELS.get(p, {}):
                ax.annotate(AN[a], (FLP[a]["flops_per_cell"], t["mean"]), fontsize=6.6, xytext=LABELS[p][a], textcoords="offset points",
                            color=col)
        ax.axhline(T["identity"]["mean"], color=C["grey"], ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.margins(x=0.12, y=0.12); ax.set_title(PN[p] + (" (10 seeds)" if src is H else " (5 seeds)"), fontsize=8.5)
    for ax in axs:
        lo, hi = ax.get_ylim()
        if hi / lo < 12:   # less than ~one decade: a few explicit, well-spaced labels
            ticks = [t for t in (0.005, 0.01, 0.02, 0.05, 0.3, 0.4, 0.6, 1.0) if lo <= t <= hi]
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax in axs[2:]: ax.set_xlabel("FLOPs per cell per step")
    for ax in axs[::2]: ax.set_ylabel("rel. $L_2$ error at $T$")
    h = [plt.Line2D([], [], marker="o", ls="", mfc=C["flux"], mec=C["flux"], label="flux-form (conservative)"),
         plt.Line2D([], [], marker="s", ls="", mfc="white", mec=C["free"], label="unconstrained NCA / CNN"),
         plt.Line2D([], [], marker="s", ls="", mfc="white", mec=C["global_"], label="FNO"),
         plt.Line2D([], [], ls=":", color=C["grey"], label="identity floor")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "fig_pareto.pdf")


# ---------------------------------------------------------------- Fig 5: mass drift
def fig_mass():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, p, src in [(axs[0], "heat", F["headline48"]), (axs[1], "shallow_water", F["matrix48"])]:
        # one fixed order for both panels: they share the y axis, so labels must match row for row
        T = src[p]; archs = [a for a in ORDER if a != "identity"][::-1]
        v = [max(T[a]["mass"] / sum(AUD[p]["scale"]), 1e-9) for a in archs]   # normalised by sum|s|
        ax.barh(range(len(archs)), v, color=[C["flux"] if a in FLUX else C["free"] for a in archs], height=0.7)
        ax.set_xscale("log"); ax.set_yticks(range(len(archs))); ax.set_yticklabels([AN[a] for a in archs])
        floor = max(AUD[p]["float32_floor"])
        ax.set_xlim(1e-9, 0.1); ax.axvspan(1e-9, floor, color=C["grey"], alpha=0.15, lw=0)
        ax.set_title(f"{PN[p]}: |total(48) $-$ total(0)| / $\\sum|s|$", fontsize=8, loc="left")
    axs[0].set_xlabel("normalised drift (log)"); axs[1].set_xlabel("normalised drift, lumped over fields (log)")
    fig.tight_layout(); save(fig, "fig_mass.pdf")


# ---------------------------------------------------------------- Fig 6: controlled ablations
def fig_ablation():
    A = F["tests"]["ablations"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    ax = axs[0]
    for k, (p, lab) in enumerate([("heat", "Heat\n(conserved)"), ("nagumo", "Nagumo\n(not conserved)")]):
        r = A[f"A4_{p}"]
        ax.bar(k - 0.18, r["mean_a"], 0.34, color=C["flux"], label="flux head" if k == 0 else None)
        ax.bar(k + 0.18, r["mean_b"], 0.34, color=C["free"], label="residual head" if k == 0 else None)
        f = r["mean_b"] / r["mean_a"]
        ax.text(k, max(r["mean_a"], r["mean_b"]) * 1.5, f"{f:.1f}$\\times$ better" if f > 1 else f"{1/f:.0f}$\\times$ worse", ha="center", fontsize=6.8)
    ax.set_yscale("log"); ax.set_xticks([0, 1]); ax.set_xticklabels(["Heat\n(conserved)", "Nagumo\n(not conserved)"])
    ax.set_ylim(3e-3, 30); ax.set_ylabel("rel. $L_2$ error"); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.3)
    ax.set_title("(a) head swap, matched backbone", loc="left", fontsize=8)
    ax = axs[1]
    a7 = A["A7_cahn_hilliard"]; ms = A["A1ms_cahn_hilliard"]
    labs = ["no clip", "clip", "clip\n+unif.", "clip\n+headr."]
    err = [ms["mean_b"], a7["abl_proj_none"]["mean"], a7["abl_proj_uniform"]["mean"], a7["abl_proj_headroom"]["mean"]]
    mass = [None, a7["abl_proj_none"]["mass"], a7["abl_proj_uniform"]["mass"], a7["abl_proj_headroom"]["mass"]]
    mass[0] = F["matrix48"]["cahn_hilliard"]["multiscale_flux_nca"]["mass"]
    ax.bar(range(4), err, color=[C["grey"], C["amber"], C["fluxlight"], C["flux"]], width=0.65)
    for i, (e, m) in enumerate(zip(err, mass)):
        mm = f"{m:.0f}" if m >= 1 else "10$^{%d}$" % int(np.floor(np.log10(m)))
        ax.text(i, e + 0.012, f"{e:.3f}", ha="center", fontsize=6.2)
        ax.text(i, 0.03, f"$\\Delta m$\n{mm}", ha="center", fontsize=6.0, color="white")
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=6.3); ax.set_ylim(0, 0.7); ax.set_ylabel("rel. $L_2$ error")
    ax.set_title("(b) bound handling, Cahn–Hilliard", loc="left", fontsize=8)
    ax = axs[2]
    for k, p in enumerate(["heat", "navier_stokes"]):
        r = A[f"A5_{p}"]
        for j, (a, col) in enumerate([("abl_k3", C["grey"]), ("abl_k5", C["fluxlight"]), ("abl_multiscale", C["flux"])]):
            ax.bar(k + (j - 1) * 0.25, r[a]["mean"], 0.23, color=col, label={"abl_k3": "3×3", "abl_k5": "5×5", "abl_multiscale": "dilated 1,2,4"}[a] if k == 0 else None)
    ax.set_yscale("log"); ax.set_xticks([0, 1]); ax.set_xticklabels(["Heat", "Navier–Stokes"])
    ax.legend(frameon=False, fontsize=6.5, loc="upper left"); ax.set_ylim(2e-3, 2)
    ax.set_title("(c) perception reach, flux head fixed", loc="left", fontsize=8)
    fig.tight_layout(); save(fig, "fig_ablation.pdf")


# ---------------------------------------------------------------- Fig 7: flux head on other backbones (reduced scale)
def fig_transfer():
    P = SF["probe24"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    pairs = [("fno_flux", "FNO"), ("resnet_iso_flux", "ResNet-S"), ("unet_iso_flux", "U-Net-S"), ("pi_nca", "NCA")]
    pdes = ["heat", "shallow_water", "cahn_hilliard"]; cols = [C["flux"], C["global_"], C["purple"]]
    for k, p in enumerate(pdes):
        rr = {r["a"]: r for r in P[p]}
        y = [rr[a]["ratio"] for a, _ in pairs]
        ax.bar(np.arange(4) + (k - 1) * 0.26, y, 0.25, color=cols[k], label=PN[p], alpha=0.85)
        for i, (a, _) in enumerate(pairs):        # the two training seeds, shown individually
            per = np.array(rr[a]["seeds_b"]) / np.array(rr[a]["seeds_a"])
            ax.scatter(i + (k - 1) * 0.26 + np.array([-0.05, 0.05]), per, s=7, color="black", zorder=4, lw=0)
    ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log"); ax.set_ylim(0.6, 13)
    ax.set_yticks([0.6, 1, 2, 4, 8]); ax.set_yticklabels(["0.6", "1", "2", "4", "8"]); ax.minorticks_off()
    ax.set_xticks(range(4)); ax.set_xticklabels([b for _, b in pairs])
    ax.set_ylabel("error ratio, state / flux head"); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=6.3)
    ax.set_title("(a) same backbone, head swapped (>1: flux head helps)", loc="left", fontsize=8)
    ax = axs[1]
    T = F["probe24"]
    models = ["finn", "pi_nca", "mc_flux_nca", "pi_nca_lumped", "fno_flux", "fno", "plain_nca"]
    for k, p in enumerate(pdes):
        y = [T[p][a]["mean"] for a in models]
        ax.scatter(np.arange(len(models)) + (k - 1) * 0.15, y, s=16, color=cols[k], label=PN[p], zorder=3)
    ax.set_yscale("log"); ax.set_xticks(range(len(models)))
    ax.set_xticklabels(["Lumped" if a == "pi_nca_lumped" else AN[a] for a in models], rotation=40, ha="right", fontsize=6.3, rotation_mode="anchor")
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2)
    ax.set_ylabel("rel. $L_2$ error"); ax.set_title("(b) conservative alternatives", loc="left", fontsize=8)
    fig.tight_layout(); save(fig, "fig_transfer.pdf")


# ---------------------------------------------------------------- Fig 8: stability without the guard
def fig_stability():
    j = json.load(open(os.path.join(R48, "stability_cahn_hilliard.json")))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    sty = {"plain_nca": (C["free"], "-"), "pi_nca": (C["flux"], "--"), "multiscale_flux_nca": (C["fluxlight"], "--"),
           "fno": (C["global_"], "-"), "resnet": (C["amber"], "-"), "unet": (C["purple"], "-"),
           "bounded_multiscale_nca": (C["flux"], "-")}
    for a, (col, ls) in sty.items():
        fc = j["results"][a]["failure_curve"]; fc = ast.literal_eval(fc) if isinstance(fc, str) else fc
        xs = [0] + [int(k) for k in fc]; ys = [0] + [100 * v for v in fc.values()]
        lab = AN[a]
        ax.plot(xs, ys, color=col, ls=ls, lw=1.5 if a == "bounded_multiscale_nca" else 1.0, label=lab, marker="o", ms=2)
    ax.axvline(48, color=C["grey"], ls=":", lw=0.8, label="accuracy-table horizon")
    ax.set_xlabel("rollout step"); ax.set_ylabel("rollouts diverged (%)"); ax.set_ylim(-3, 103)
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", bbox_to_anchor=(0.0, 0.97))
    ax.set_xlim(-2, 98); ax.set_xticks([0, 24, 48, 72, 96])
    ax.set_title("Cahn–Hilliard, divergence guard disabled (16$^2$)", fontsize=8, loc="left")
    save(fig, "fig_stability.pdf")


# ---------------------------------------------------------------- Fig 9: error growth over the horizon (heat)
def fig_growth():
    T = F["headline48"]["heat"]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for a, col, ls in [("plain_nca", C["free"], "-"), ("pi_nca", C["flux"], "-"), ("mc_flux_nca", C["flux"], "--"),
                       ("multiscale_flux_nca", C["fluxlight"], "-"), ("resnet", C["amber"], "-"), ("unet", C["purple"], "-"),
                       ("fno", C["global_"], "-")]:
        ax.plot([12, 24, 36, 48], T[a]["q"], color=col, ls=ls, marker="o", ms=2.5, lw=1, label=AN[a])
    ax.set_yscale("log"); ax.set_xticks([12, 24, 36, 48]); ax.set_xlabel("rollout step (training horizon $K{=}12$)")
    ax.set_ylabel("rel. $L_2$ error"); ax.legend(frameon=False, fontsize=5.8, ncol=2)
    ax.set_title("Heat: error accumulation over the rollout", fontsize=8, loc="left")
    save(fig, "fig_growth.pdf")


# ---------------------------------------------------------------- Fig 10: qualitative rollouts + mass traces
def fig_rollouts():
    T = os.path.join(R48, "traj")
    cases = [("heat", "MS-PI-NCA", "Heat"), ("shallow_water", "MC-PI-NCA", "Shallow water ($h$)"), ("nagumo", "MS-PI-NCA", "Nagumo")]
    ts = [0, 16, 32, 48, 64]
    fig = plt.figure(figsize=(6.6, 6.6))
    outer = fig.add_gridspec(3, 2, width_ratios=[5, 2.1], hspace=0.28, wspace=0.12)
    for ci, (p, name, title) in enumerate(cases):
        z = np.load(os.path.join(T, f"{p}_2d.npz"), allow_pickle=True)
        s, m = z["solver"], z["model"]
        vmin, vmax = s.min(), s.max(); err = np.abs(m - s); emax = err[ts].max()
        g = outer[ci, 0].subgridspec(3, 5, hspace=0.05, wspace=0.05)
        for ri, (arr, lab, cmap, lo, hi) in enumerate([(s, "solver", "magma", vmin, vmax), (m, name, "magma", vmin, vmax),
                                                         (err, "|error|", "Greys", 0, emax)]):
            for k, t in enumerate(ts):
                ax = fig.add_subplot(g[ri, k]); ax.imshow(arr[t], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4)
                if ri == 0: ax.set_title(f"$t={t}$", fontsize=7)
                if k == 0: ax.set_ylabel(lab, fontsize=6.5)
        ax = fig.add_subplot(outer[ci, 1])
        tt = np.arange(len(s)); s64 = s.astype(np.float64); m64 = m.astype(np.float64); ms0 = s64[0].sum()
        ds = np.abs(s64.reshape(len(s), -1).sum(1) / ms0 - 1); dm = np.abs(m64.reshape(len(m), -1).sum(1) / ms0 - 1)
        ax.semilogy(tt, np.maximum(ds, 1e-9), color="k", lw=1.1, label="solver")
        ax.semilogy(tt, np.maximum(dm, 1e-9), color=C["flux"], lw=1.1, ls="--", label=name)
        ax.set_ylim(5e-10, 3); ax.axhspan(5e-10, 3e-7, color=C["grey"], alpha=0.15, lw=0, label="float32 round-off")
        ax.set_title(f"{title}: relative change of total", fontsize=7); ax.tick_params(labelsize=6)
        ax.legend(frameon=False, fontsize=5.8, loc="upper right" if ci < 2 else "center right")
        ax.axvline(48, color=C["grey"], ls=":", lw=0.7)
        if ci == 2: ax.set_xlabel("step", fontsize=7)
    save(fig, "fig_rollouts.pdf")


# ---------------------------------------------------------------- Fig 11: replication at 64^2
def fig_replication():
    A, B = F["matrix48"], F["matrix64"]
    pdes = ["adv_diff", "shallow_water", "wave", "cahn_hilliard", "navier_stokes"]
    archs = ["pi_nca", "mc_flux_nca", "multiscale_flux_nca", "spectral_flux_nca", "plain_nca", "fno"]
    fig, axs = plt.subplots(1, len(pdes), figsize=(7.0, 2.1), sharey=False)
    for ax, p in zip(axs, pdes):
        for k, a in enumerate(archs):
            x48 = A[p][a]["mean"]; x64 = B[p][a]["mean"]
            col = C["flux"] if a in FLUX else (C["global_"] if a == "fno" else C["free"])
            ax.plot([0, 1], [x48, x64], color=col, marker="o", ms=2.5, lw=0.9)
            ax.text(1.05, x64, AN[a], fontsize=5.2, va="center", color=col)
        ax.set_yscale("log"); ax.set_xticks([0, 1]); ax.set_xticklabels(["48$^2$", "64$^2$"]); ax.set_xlim(-0.2, 1.9)
        ax.set_title(PN[p], fontsize=7.5)
    axs[0].set_ylabel("rel. $L_2$ error (mean)")
    fig.tight_layout(); save(fig, "fig_replication.pdf")


def fig_guide():
    fig, ax = plt.subplots(figsize=(7.0, 2.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 36)

    def box(x, y, w, h, t, fc, fs=6.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec="#444", lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.2)

    def arr(x0, y0, x1, y1, t=None, dx=0.0, dy=0.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#444"))
        if t:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, t, fontsize=6.5, ha="center", color="#333", style="italic")

    Q, Y, N, B = "#f2f2f2", "#d5ecd9", "#f8d9c8", "#e3ebf7"
    box(0.5, 13, 21, 10, "Does every field obey a\nsource-free balance law\non its own?", Q)
    box(29, 25, 21, 9, "Use a flux head with\none flux pair per field\n(PI-NCA, MC-PI-NCA)", Y)
    box(29, 2, 21, 9, "Use a residual head;\ndo not impose\nconservation", N)
    box(57.5, 25, 18, 9, "Does the reference\nconfine the state to\na hard range?", Q)
    box(82, 30, 17.5, 5, "clip + headroom\nrestoration", Y, 6.3)
    box(82, 23, 17.5, 5, "no restoration", Y, 6.3)
    box(57.5, 8, 42, 10, "Globally coupled dynamics (e.g. a Poisson\nsolve)? Widen the perception (dilations) or add\na global stream; expect a gap to global operators.", B, 6.3)
    arr(21.8, 20, 29, 29, "yes", -1.8, 1.6)
    arr(21.8, 16, 29, 7, "no", -1.8, -1.9)
    arr(50.3, 29.5, 57.5, 29.5)
    arr(75.8, 31, 82, 32.5, "yes", 0, 1.3)
    arr(75.8, 28, 82, 25.5, "no", 0, -2.0)
    arr(66.5, 25, 66.5, 18.3)
    save(fig, "fig_guide.pdf")


for f in [fig_guide, fig_method, fig_regime, fig_vs_nca, fig_source, fig_pareto, fig_mass, fig_ablation, fig_transfer,
          fig_stability, fig_growth, fig_rollouts]:
    f()
