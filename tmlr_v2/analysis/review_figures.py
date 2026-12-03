"""Main-text figures for the review experiments.

python review_figures.py <orig_results_dir> <merged_new_json> <reviewfacts.json> <paper/figures dir>
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ORIG, NEW, FACTS, OUT = sys.argv[1:5]
NEWJ, F = json.load(open(NEW)), json.load(open(FACTS))

# same style as paper/analysis/figures.py
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "mathtext.fontset": "cm", "font.serif": ["DejaVu Serif"]})
C = dict(flux="#0072B2", free="#D55E00", global_="#009E73", grey="#7f7f7f", amber="#E69F00", purple="#CC79A7")


def orig(name, a, k=None):
    j = json.load(open(os.path.join(ORIG, name)))
    x = np.asarray(j["results"][a]["_per_ic_rel_l2"], float).reshape(len(j["seeds"]), -1)
    return x[:k] if k else x


def new(name, a):
    n = NEWJ[name]
    return np.asarray(n["results"][a]["per_ic"], float).reshape(len(n["seeds"]), -1)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    fig.savefig(os.path.join(os.path.dirname(NEW), name.replace(".pdf", ".png")), bbox_inches="tight", dpi=130)
    plt.close(fig)
    print("wrote", name)


# ---- Cahn-Hilliard: no bound -> clip + restore (-> limiter for flux models), seeds 0-4
def fig_bounds():
    CH = "bench_cahn_hilliard_headline.json"
    b5 = lambda a: next(new(f, a) for f in ("bench_cahn_hilliard_bounds5.json", "bench_cahn_hilliard_bounds5_b16.json",
                                              "bench_cahn_hilliard_bounds5_fno.json") if a in NEWJ.get(f, {}).get("results", {}))
    rows = [  # label, colour, unbounded, clip + restore, limiter
        ("FNO-S", C["global_"], orig(CH, "fno_small", 5), b5("fno_small_cliprest"), None),
        ("FNO", C["global_"], orig(CH, "fno", 5), b5("fno_cliprest"), None),
        ("U-Net-S", C["free"], orig(CH, "unet_iso", 5), b5("unet_iso_cliprest"), None),
        ("NCA", C["free"], orig(CH, "plain_nca", 5), b5("plain_nca_cliprest"), None),
        ("ResNet-S", C["free"], orig(CH, "resnet_iso", 5), b5("resnet_iso_cliprest"), None),
        ("U-Net", C["free"], orig(CH, "unet", 5), b5("unet_cliprest"), None),
        ("ResNet", C["free"], orig(CH, "resnet", 5), b5("resnet_cliprest"), None),
        ("PI-NCA", C["flux"], orig(CH, "pi_nca", 5), orig(CH, "bounded_cons_nca", 5), b5("pi_nca_lim")),
        ("MS-PI-NCA", C["flux"], orig(CH, "multiscale_flux_nca", 5), orig(CH, "bounded_multiscale_nca", 5), b5("ms_pi_nca_lim")),
    ]
    finn = new("bench_cahn_hilliard_review5.json", "finn")
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ys = np.arange(len(rows))[::-1].astype(float)
    for y, (lab, col, U, Cr, L) in zip(ys, rows):
        mu, mc = U.mean(), Cr.mean()
        ax.annotate("", xy=(mc, y), xytext=(mu, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, alpha=0.8))
        ax.scatter(U.mean(1), [y] * len(U), s=9, facecolor="white", edgecolor=col, lw=0.7, zorder=3)
        ax.scatter(Cr.mean(1), [y] * len(Cr), s=9, color=col, zorder=3)
        ax.scatter([mc], [y], s=40, marker="|", color=col, lw=1.6, zorder=4)
        if L is not None:
            ml = L.mean()
            ax.annotate("", xy=(ml, y), xytext=(mc, y),
                        arrowprops=dict(arrowstyle="-|>", color=C["purple"], lw=1.0, ls="--"))
            ax.scatter(L.mean(1), [y] * len(L), s=12, marker="D", color=C["purple"], zorder=3)
    yf = ys[-1] - 1
    ax.scatter(finn.mean(1), [yf] * len(finn), s=9, color=C["amber"], zorder=3)
    ax.scatter([finn.mean()], [yf], s=40, marker="|", color=C["amber"], lw=1.6, zorder=4)
    ax.set_yticks(list(ys) + [yf]); ax.set_yticklabels([r[0] for r in rows] + ["FINN-style"])
    ax.set_xscale("log"); ax.set_xlim(0.15, 1.1)
    ax.set_xticks([0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]); ax.set_xticklabels(["0.15", "0.2", "0.3", "0.4", "0.5", "0.7", "1.0"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Error on Cahn–Hilliard (relative $L_2$, per-seed means; seeds 0–4)")
    ax.grid(axis="y", alpha=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec="k", ms=4, label="no bound"),
         Line2D([], [], marker="o", ls="", color="k", ms=4, label="clip + restore (flux: +B)"),
         Line2D([], [], marker="D", ls="", color=C["purple"], ms=4, label="local flux limiter"),
         Line2D([], [], marker="o", ls="", color=C["amber"], ms=4, label="FINN-style (unbounded)")]
    ax.legend(handles=h, loc="lower right", frameon=False)
    save(fig, "fig_bounds.pdf")


# ---- recipe sweep (seed 1): error relative to the shared recipe
def fig_recipe():
    PN = {"shallow_water": "Shallow water", "cahn_hilliard": "Cahn–Hilliard", "heat": "Heat",
          "adv_diff": "Adv.–diff.", "navier_stokes": "Navier–Stokes"}
    FLUX = {"pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca",
            "spectral_flux_nca"}
    order = ["shallow_water", "adv_diff", "heat", "cahn_hilliard", "navier_stokes"]
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    for i, pde in enumerate(order):
        models = sorted(F["sweep"][pde])
        for j, a in enumerate(models):
            s = F["sweep"][pde][a]; base = s["0.001:constant"]
            x = i + (j - (len(models) - 1) / 2) * 0.11
            col = C["flux"] if a in FLUX else (C["global_"] if a == "fno" else C["free"])
            for key, mk in (("0.003:constant", "o"), ("0.001:cosine", "^")):
                if key in s:
                    ax.scatter(x, s[key] / base, marker=mk, s=16, color=col, alpha=0.85, zorder=3, lw=0)
    ax.axhline(1, color="k", lw=0.7)
    ax.set_yscale("log"); ax.set_ylim(0.4, 7)
    ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 4]); ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "4"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(len(order))); ax.set_xticklabels([PN[p] for p in order])
    ax.set_ylabel("Error / shared recipe\n(below 1: change helps)")
    ax.grid(axis="x", alpha=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color="k", ms=4, label="lr $3\\times10^{-3}$"),
         Line2D([], [], marker="^", ls="", color="k", ms=4, label="cosine decay"),
         Line2D([], [], marker="s", ls="", color=C["flux"], ms=4, label="flux-form"),
         Line2D([], [], marker="s", ls="", color=C["free"], ms=4, label="NCA / CNN"),
         Line2D([], [], marker="s", ls="", color=C["global_"], ms=4, label="FNO")]
    ax.legend(handles=h, loc="upper left", ncol=5, frameon=False, bbox_to_anchor=(0, 1.13))
    save(fig, "fig_recipe.pdf")


fig_bounds()
fig_recipe()
