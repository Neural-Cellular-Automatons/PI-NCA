"""Seed-level tables and the audit-derived tables (run after tables.py; overwrites the
paired-test tables with seed-aware versions).
Usage: python -I tables_seed.py <inputs_dir>"""
import json, os, sys
import numpy as np

IN = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables")
S = json.load(open(os.path.join(HERE, "seedfacts.json")))
F = json.load(open(os.path.join(HERE, "facts.json")))
A = json.load(open(os.path.join(HERE, "audit.json")))["solver"]
FL = json.load(open(os.path.join(HERE, "flops.json")))
R48 = os.path.join(IN, "results/results")
flags = np.load(os.path.join(HERE, "ns_ref_diverged.npy")).reshape(10, 8)

PN = dict(heat="Heat", adv_diff="Adv.--diff.", shallow_water="Shallow water", wave="Wave",
          cahn_hilliard="Cahn--Hilliard", allen_cahn="Allen--Cahn", navier_stokes="Navier--Stokes",
          gray_scott="Gray--Scott", nagumo="Nagumo", fitzhugh_nagumo="FitzHugh--Nagumo")
AN = dict(pi_nca="PI-NCA", mc_flux_nca="MC-PI-NCA", bounded_cons_nca="PI-NCA+B",
          multiscale_flux_nca="MS-PI-NCA", bounded_multiscale_nca="MS-PI-NCA+B",
          spectral_flux_nca="SF-PI-NCA", plain_nca="NCA", fno="FNO", fno_small="FNO-S",
          resnet="ResNet", resnet_iso="ResNet-S", unet="U-Net", unet_iso="U-Net-S", identity="Identity",
          fno_flux="FNO+flux", resnet_iso_flux="ResNet-S+flux", unet_iso_flux="U-Net-S+flux",
          finn="FINN-style", finn_src="FINN-style+source", pi_nca_lumped="PI-NCA (lumped)",
          abl_flux="flux head", abl_residual="residual head", abl_proj_headroom="clip+headroom",
          abl_proj_none="clip only", abl_proj_uniform="clip+uniform", abl_multiscale="dilated {1,2,4}",
          abl_k3="3x3", abl_k5="5x5")
ORDER = ["pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca",
         "spectral_flux_nca", "plain_nca", "resnet_iso", "unet_iso", "fno_small", "resnet", "unet", "fno", "identity"]


def w(name, s):
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8").write(s); print("wrote", name)


def num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return "--"
    if x == 0: return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -3 <= e < 3: return f"{x:.{max(d - 1 - e, 0)}f}"
    return f"${x / 10 ** e:.{d-1}f}\\!\\times\\!10^{{{e}}}$"


def sci(x):
    if x is None or not np.isfinite(x): return "--"
    if x == 0: return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = round(x / 10 ** e, 1)
    if m >= 10: m, e = m / 10, e + 1
    if e == 0: return f"{m:.1f}"
    if e == 1: return f"{m * 10:.0f}"
    return f"${m:.1f}\\!\\cdot\\!10^{{{e}}}$"


def pf(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def ci(r):
    lo, hi = r["ratio_ci"]
    s = f"{r['ratio']:.2f} [{lo:.2f}, {hi:.2f}]"
    return f"\\textbf{{{s}}}" if (lo > 1 or hi < 1) else s


def pm(m, s):
    return f"{num(m)}\\,$\\pm$\\,{num(s, 2)}"


# --- PI-NCA vs NCA (reference comparison, unmatched widths)
rows = [f"{PN[r['pde']]} & {pm(r['mean_a'], r['sd_a'])} & {pm(r['mean_b'], r['sd_b'])} & {ci(r)} & {r['k']}/{r['n_seeds']} & {pf(r['p_seed'])} \\\\"
        for r in S["vsnca"]]
w("vsnca", "\\begin{tabular}{@{}l r r r c r@{}}\n\\toprule\nPhenomenon & PI-NCA & NCA & NCA / PI-NCA [95\\% CI] & Seeds & $p_{\\mathrm{seed}}$ \\\\\n\\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- confirmatory comparisons
rows = []
for r in S["claims"]:
    rows.append(f"{PN[r['pde']]} & {AN[r['a']]} & {pm(r['mean_a'], r['sd_a'])} & {AN[r['b']]} & {pm(r['mean_b'], r['sd_b'])} & {ci(r)} & {r['k']}/{r['n_seeds']} & {pf(r['p_seed'])} \\\\")
w("claims", "\\begin{tabular}{@{}l l r l r r c r@{}}\n\\toprule\nPhenomenon & Model A & Error A & Model B & Error B & B / A [95\\% CI] & Seeds A$<$B & $p_{\\mathrm{seed}}$ \\\\\n\\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- ablations (head swap, projection, bound handling, perception)
L = []
for i, r in enumerate(S["headswap"]):
    L.append(f"{'Head' if i == 0 else ''} & {PN[r['pde']]}: flux vs.\\ residual head & {pm(r['mean_a'], r['sd_a'])} & {pm(r['mean_b'], r['sd_b'])} & {ci(r)} & {r['k']}/{r['n_seeds']} \\\\")
L.append("\\midrule")
lab = {("bounded_cons_nca", "pi_nca"): "PI-NCA+B vs.\\ PI-NCA",
       ("abl_proj_headroom", "abl_proj_none"): "clip+headroom vs.\\ clip only",
       ("abl_proj_headroom", "abl_proj_uniform"): "clip+headroom vs.\\ clip+uniform",
       ("bounded_multiscale_nca", "multiscale_flux_nca"): "MS-PI-NCA+B vs.\\ MS-PI-NCA",
       ("abl_multiscale", "abl_k3"): "dilated $\\{1,2,4\\}$ vs.\\ $3\\times3$",
       ("abl_k5", "abl_k3"): "$5\\times5$ vs.\\ $3\\times3$"}
grp = {("bounded_cons_nca", "pi_nca"): "Projection", ("abl_proj_headroom", "abl_proj_none"): "Bound handling",
       ("abl_multiscale", "abl_k3"): "Perception"}
seen = set()
for r in S["ablations"]:
    key = (r["a"], r["b"]); g = grp.get(key, "") if key not in seen else ""
    if g and seen: L.append("\\midrule")
    seen.add(key)
    L.append(f"{g} & {PN[r['pde']]}: {lab[key]} & {pm(r['mean_a'], r['sd_a'])} & {pm(r['mean_b'], r['sd_b'])} & {ci(r)} & {r['k']}/{r['n_seeds']} \\\\")
w("ablations", "\\begin{tabular}{@{}l l r r r c@{}}\n\\toprule\nStudy & Comparison (A vs.\\ B) & Error A & Error B & B / A [95\\% CI] & Seeds A$<$B \\\\\n\\midrule\n"
  + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")

# --- replicate runs of the identical PI-NCA architecture on heat
rows = [f"{k} & " + " & ".join(num(x) for x in v["seeds"]) + f" & {num(v['mean'])} \\\\" for k, v in S["replicates_heat"].items()]
w("replicates", "\\begin{tabular}{@{}l rrrrr r@{}}\n\\toprule\nRun & seed 0 & seed 1 & seed 2 & seed 3 & seed 4 & Mean \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- seed dispersion (coefficient of variation of per-seed means), main matrix
P = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard", "allen_cahn", "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]
PS = dict(heat="Heat", adv_diff="AD", shallow_water="SW", wave="Wave", cahn_hilliard="CH", allen_cahn="AC",
          navier_stokes="NS", gray_scott="GS", nagumo="Nag.", fitzhugh_nagumo="FHN")
rows = []
for a in ORDER[:-1]:
    rows.append(f"{AN[a]} & " + " & ".join(f"{S['seed_cv'][p][a]['sd'] / S['seed_cv'][p][a]['mean']:.2f}" for p in P) + " \\\\")
w("seedcv", "\\begin{tabular}{@{}l " + "r" * 10 + "@{}}\n\\toprule\nModel & " + " & ".join(PS[p] for p in P) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- normalised drift on the conservative phenomena (main matrix; lumped over fields, as recorded)
cons = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard"]
rows = []
for a in ORDER[:-1]:
    cells = []
    for p in cons:
        scale = sum(A[p]["scale"])                    # lumped drift is normalised by the lumped |field| total
        cells.append(sci(F["matrix48"][p][a]["mass"] / scale))
    rows.append(f"{AN[a]} & " + " & ".join(cells) + " \\\\")
rows.append("\\midrule")
rows.append("Reference solver & " + " & ".join(sci(max(A[p]["solver_rel_change_mean"])) for p in cons) + " \\\\")
rows.append("float32 summation floor & " + " & ".join(sci(max(A[p]["float32_floor"])) for p in cons) + " \\\\")
w("drift", "\\begin{tabular}{@{}l rrrrr@{}}\n\\toprule\nModel & " + " & ".join(PN[p] for p in cons) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- per-field drift on shallow water (seed 0, the only seed with per-field values recorded)
j = json.load(open(os.path.join(R48, "bench_shallow_water_full.json")))["results"]
sc = A["shallow_water"]["scale"]
rows = []
for a in ["pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "spectral_flux_nca", "plain_nca", "resnet_iso", "unet_iso", "resnet", "unet", "fno"]:
    v = j[a]["_per_channel_cons_err"]
    rows.append(f"{AN[a]} & " + " & ".join(f"{sci(x)} ({sci(x / s)})" for x, s in zip(v, sc)) + " \\\\")
w("swfield", "\\begin{tabular}{@{}l rrr@{}}\n\\toprule\nModel & height $h$ & momentum $hu$ & momentum $hv$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- cost: parameters vs analytic FLOPs per cell
rows = []
for a in ["pi_nca", "mc_flux_nca", "multiscale_flux_nca", "spectral_flux_nca", "plain_nca", "resnet_iso", "unet_iso", "fno_small", "resnet", "unet", "fno"]:
    r = FL[a]
    rows.append(f"{AN[a]} & {int(r['params_est']):,} & {r['flops_per_cell'] / 1e3:.1f} & {r['flops_per_cell'] / FL['pi_nca']['flops_per_cell']:.2f} \\\\")
w("flops", "\\begin{tabular}{@{}l r r r@{}}\n\\toprule\nModel & Parameters & kFLOP per cell per step & Relative to PI-NCA \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- Navier--Stokes with the diverged-reference ICs excluded
H = json.load(open(os.path.join(R48, "bench_navier_stokes_headline.json")))["results"]
rows = []
vals = []
for a in ORDER:
    e = np.array(H[a]["_per_ic_rel_l2"]).reshape(10, 8)
    vals.append((e[~flags].mean(), e.mean(), a))
for i, (c, al, a) in enumerate(sorted(vals)):
    rows.append(f"{i+1} & {AN[a]} & {num(c)} & {num(al)} \\\\")
w("nsclean", "\\begin{tabular}{@{}r l r r@{}}\n\\toprule\nRank & Model & Clean ICs ($n=75$) & All ICs ($n=80$) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# --- probes, now descriptive: per-seed values and k/2
rows = []
for p in ["heat", "shallow_water", "cahn_hilliard"]:
    for r in S["probe24"][p]:
        rows.append(f"{PN[p]} & {AN[r['a']]} vs.\\ {AN[r['b']]} & {num(r['seeds_a'][0])}, {num(r['seeds_a'][1])} & {num(r['seeds_b'][0])}, {num(r['seeds_b'][1])} & {r['ratio']:.2f} & {r['k']}/2 \\\\")
    if p != "cahn_hilliard": rows.append("\\midrule")
w("probeseed", "\\begin{tabular}{@{}l l r r r c@{}}\n\\toprule\nPhenomenon & A vs.\\ B & A (seed 0, 1) & B (seed 0, 1) & B / A & Seeds A$<$B \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
