"""Every numeric table in the paper, emitted as LaTeX from saved results (no hand-typed numbers).
Usage: python -I tables.py <inputs_dir>  -> writes analysis/tables/<name>.tex"""
import json, os, sys, ast
import numpy as np
from scipy.stats import kendalltau

IN = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables"); os.makedirs(OUT, exist_ok=True)
F = json.load(open(os.path.join(HERE, "facts.json")))
R48 = os.path.join(IN, "results/results"); R64 = os.path.join(IN, "gpu_bench/GPU Bench results/results")
RP = os.path.join(IN, "repo/results")

PDES = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard", "allen_cahn",
        "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]
PN = dict(heat="Heat", adv_diff="Adv.--diff.", shallow_water="Shallow water", wave="Wave",
          cahn_hilliard="Cahn--Hilliard", allen_cahn="Allen--Cahn", navier_stokes="Navier--Stokes",
          gray_scott="Gray--Scott", nagumo="Nagumo", fitzhugh_nagumo="FitzHugh--Nagumo")
PS = dict(heat="Heat", adv_diff="AD", shallow_water="SW", wave="Wave", cahn_hilliard="CH", allen_cahn="AC",
          navier_stokes="NS", gray_scott="GS", nagumo="Nag.", fitzhugh_nagumo="FHN")
AN = dict(pi_nca="PI-NCA", mc_flux_nca="MC-PI-NCA", bounded_cons_nca="PI-NCA+B",
          multiscale_flux_nca="MS-PI-NCA", bounded_multiscale_nca="MS-PI-NCA+B",
          spectral_flux_nca="SF-PI-NCA", plain_nca="NCA", fno="FNO", fno_small="FNO-S",
          resnet="ResNet", resnet_iso="ResNet-S", unet="U-Net", unet_iso="U-Net-S", identity="Identity",
          fno_flux="FNO+flux", resnet_iso_flux="ResNet-S+flux", unet_iso_flux="U-Net-S+flux",
          finn="FINN-style", finn_src="FINN-style+source", pi_nca_lumped="PI-NCA (lumped)")
ORDER = ["pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca",
         "spectral_flux_nca", "plain_nca", "resnet_iso", "unet_iso", "fno_small", "resnet", "unet", "fno", "identity"]


def w(name, s):
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8").write(s)
    print("wrote", name)


def num(x, d=3):
    """Compact significant-figure formatting for tables."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -3 <= e < 3:
        return f"{x:.{max(d - 1 - e, 0)}f}"
    m = x / 10 ** e
    return f"${m:.{d-1}f}\\!\\times\\!10^{{{e}}}$"


def sci(x):
    if x is None:
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if 1 <= e <= 3:
        return f"{x:.0f}"
    if e == 0:
        return f"{x:.1f}"
    if -2 <= e < 0:
        return f"{x:.2g}"
    return f"$10^{{{e}}}$" if abs(x / 10 ** e - 1) < 0.05 else f"${x/10**e:.1f}\\!\\cdot\\!10^{{{e}}}$"


def pfmt(p):
    if p < 1e-4:
        e = int(np.floor(np.log10(p)))
        return f"$<\\!10^{{{e+1}}}$"
    return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"


def pexp(p):
    """Complete inline expression, safe inside running text."""
    if p < 1e-4:
        return f"$p<10^{{{int(np.floor(np.log10(p))) + 1}}}$"
    return f"$p={p:.2g}$" if p < 0.1 else f"$p={p:.2f}$"


# ---------------------------------------------------------------- Table: full 48^2 matrix
M = F["matrix48"]
rows = []
for a in ORDER:
    cells = []
    for p in PDES:
        t = M[p][a]; s = num(t["mean"])
        if t["rank"] == 1: s = f"\\textbf{{{s}}}"
        elif t["rank"] == 2: s = f"\\underline{{{s}}}"
        cells.append(s)
    rows.append(f"{AN[a]} & {M['heat'][a]['params']:,} & " + " & ".join(cells) + " \\\\")
    if a in ("spectral_flux_nca", "fno"):
        rows.append("\\midrule")
hdr = " & ".join(PS[p] for p in PDES)
w("matrix48", "\\begin{tabular}{@{}l r " + "r" * 10 + "@{}}\n\\toprule\nModel & Params & " + hdr +
  " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: PI-NCA vs NCA
rows = []
for r in F["tests"]["pinca_vs_nca"]:
    verdict = "PI-NCA better" if (r["sig"] and r["ratio"] > 1) else ("NCA better" if r["sig"] else "no significant difference")
    rows.append(f"{PN[r['pde']]} & {num(r['mean_a'])} & {num(r['mean_b'])} & {r['ratio']:.2f} & {r['win']:.2f} & {pfmt(r['p_holm'])} & {verdict} \\\\")
w("vsnca", "\\begin{tabular}{@{}l r r r r r l@{}}\n\\toprule\nPhenomenon & PI-NCA & NCA & NCA/PI-NCA & Win & $p_{\\mathrm{Holm}}$ & Verdict \\\\\n\\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: confirmatory paired tests
rows = []
P48 = {**{p: M[p] for p in PDES}}
for r in F["tests"]["claims"]:
    src = F["headline48"] if r["n"] == 80 else F["matrix48"]
    pa, pb = src[r["pde"]][r["a"]]["params"], src[r["pde"]][r["b"]]["params"]
    rows.append(f"{PN[r['pde']]} & {AN[r['a']]} & {pa:,} & {num(r['mean_a'])} & {AN[r['b']]} & {pb:,} & {num(r['mean_b'])} & {r['win']:.2f} & {pfmt(r['p_holm'])}{'' if r['sig'] else '$^\\dagger$'} & {r['n']} \\\\")
w("claims", "\\begin{tabular}{@{}l l r r l r r r r r@{}}\n\\toprule\nPhenomenon & Model & Params & Error & vs.\\ & Params & Error & Win & $p_{\\mathrm{Holm}}$ & $n$ \\\\\n\\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: ablation summary
A = F["tests"]["ablations"]
L = []
def ab(label, setting, err, mass, note):
    L.append(f"{label} & {setting} & {num(err)} & {sci(mass)} & {note} \\\\")
r = A["A4_heat"]; ab("Head", "Heat, flux head", r["mean_a"], r["mass"]["abl_flux"], f"{r['ratio']:.1f}$\\times$ lower error, win {r['win']:.2f}")
ab("", "Heat, residual head", r["mean_b"], r["mass"]["abl_residual"], f"params {r['params']['abl_flux']:,} vs.\\ {r['params']['abl_residual']:,}")
r = A["A4_nagumo"]; ab("", "Nagumo, flux head", r["mean_a"], r["mass"]["abl_flux"], f"{1/r['ratio']:.0f}$\\times$ higher error, win {r['win']:.2f}")
ab("", "Nagumo, residual head", r["mean_b"], r["mass"]["abl_residual"], "reaction changes the total")
L.append("\\midrule")
for key, pde, src in [("A1_ch", "cahn_hilliard", F["headline48"]), ("A1_ac", "allen_cahn", M), ("A1_heat", "heat", F["headline48"]), ("A1_sw", "shallow_water", M)]:
    r = A[key]; t = src[pde]
    ab("Projection" if key == "A1_ch" else "", f"{PN[pde]}, PI-NCA", r["mean_b"], t["pi_nca"]["mass"], "")
    ab("", f"{PN[pde]}, PI-NCA+B", r["mean_a"], t["bounded_cons_nca"]["mass"], f"win {r['win']:.2f}, {pexp(r['p'])}, $n={r['n']}$")
L.append("\\midrule")
a7 = A["A7_cahn_hilliard"]; ms = A["A1ms_cahn_hilliard"]
ab("Bound handling", "CH, no clip", ms["mean_b"], F["matrix48"]["cahn_hilliard"]["multiscale_flux_nca"]["mass"], "MS-PI-NCA backbone, 5 seeds")
ab("", "CH, clip only", a7["abl_proj_none"]["mean"], a7["abl_proj_none"]["mass"], "bounded, not conservative")
ab("", "CH, clip + uniform offset", a7["abl_proj_uniform"]["mean"], a7["abl_proj_uniform"]["mass"], "conservative, bound not guaranteed")
ab("", "CH, clip + headroom", a7["abl_proj_headroom"]["mean"], a7["abl_proj_headroom"]["mass"],
   f"vs.\\ clip only $p={pfmt(A['A7_cahn_hilliard_head_vs_none']['p'])}$; vs.\\ uniform $p={pfmt(A['A7_cahn_hilliard_head_vs_unif']['p'])}$")
L.append("\\midrule")
for p in ["heat", "navier_stokes"]:
    r = A[f"A5_{p}"]
    for k, (a, lab) in enumerate([("abl_k3", "$3\\times3$"), ("abl_k5", "$5\\times5$"), ("abl_multiscale", "dilated $\\{1,2,4\\}$")]):
        note = f"{r[a]['params']:,} params" + (f"; vs.\\ $3\\times3$: win {A[f'A5_{p}_ms_vs_k3']['win']:.2f}, {pexp(A[f'A5_{p}_ms_vs_k3']['p'])}" if a == "abl_multiscale" else "")
        L.append(f"{'Perception' if (p == 'heat' and k == 0) else ''} & {PN[p]}, {lab} & {num(r[a]['mean'])} & -- & {note} \\\\")
w("ablations", "\\begin{tabular}{@{}l l r r l@{}}\n\\toprule\nStudy & Setting & Error & Mass drift & Reading \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: reduced-scale probes (24^2)
T = F["probe24"]
models = ["finn", "finn_src", "pi_nca", "mc_flux_nca", "bounded_cons_nca", "pi_nca_lumped", "plain_nca",
          "fno_flux", "fno", "resnet_iso_flux", "resnet_iso", "unet_iso_flux", "unet_iso", "identity"]
rows = []
for a in models:
    cells = []
    for p in ["heat", "shallow_water", "cahn_hilliard"]:
        t = T[p][a]; s = num(t["mean"])
        if t["rank"] == 1: s = f"\\textbf{{{s}}}"
        elif t["rank"] == 2: s = f"\\underline{{{s}}}"
        cells += [s, sci(t["mass"])]
    cons = "yes" if a in {"finn", "pi_nca", "mc_flux_nca", "bounded_cons_nca", "fno_flux", "resnet_iso_flux", "unet_iso_flux"} else ("lumped" if a == "pi_nca_lumped" else ("trivially" if a == "identity" else "no"))
    rows.append(f"{AN[a]} & {T['heat'][a]['params']:,} & {cons} & " + " & ".join(cells) + " \\\\")
    if a in ("plain_nca", "unet_iso"): rows.append("\\midrule")
w("probe24", "\\begin{tabular}{@{}l r l rr rr rr@{}}\n\\toprule\n& & & \\multicolumn{2}{c}{Heat} & \\multicolumn{2}{c}{Shallow water} & \\multicolumn{2}{c}{Cahn--Hilliard} \\\\\n"
  "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nModel & Params & Conserves & Error & Drift & Error & Drift & Error & Drift \\\\\n\\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: 64^2 replication (batch-level, like-for-like with 48^2 batch-level)
def batchmeans(d, name):
    j = json.load(open(os.path.join(d, name)))
    return {a: (m["rel_l2"]["mean"], m["rel_l2"].get("n")) for a, m in j["results"].items()}
reps = ["adv_diff", "shallow_water", "wave", "cahn_hilliard", "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]
archs = ["pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca", "spectral_flux_nca", "plain_nca", "fno_small", "fno"]
B48 = {p: batchmeans(R48, f"bench_{p}_full.json") for p in reps}
B64 = {p: batchmeans(R64, f"bench_{p}_full.json") for p in reps}
rows = []
for a in archs:
    cells = []
    for p in reps:
        x = B64[p][a][0]; best = min(v[0] for k, v in B64[p].items() if k in archs)
        s = num(x, 2) + ("$^{*}$" if B64[p][a][1] == 1 else "")
        cells.append(f"\\textbf{{{s}}}" if x == best else s)
    rows.append(f"{AN[a]} & " + " & ".join(cells) + " \\\\")
rows.append("\\midrule")
rows.append("\\multicolumn{" + str(len(reps) + 1) + "}{@{}l}{\\emph{Same nine models at $48^2$ (5 seeds), same estimator; winner among these nine:}} \\\\")
for_lab = []
for p in reps:
    k = min((v[0], kk) for kk, v in B48[p].items() if kk in archs)[1]
    for_lab.append(AN[k])
rows.append("Winner at $48^2$ & " + " & ".join(for_lab) + " \\\\")
for_lab = [AN[min((v[0], kk) for kk, v in B64[p].items() if kk in archs)[1]] for p in reps]
rows.append("Winner at $64^2$ & " + " & ".join(for_lab) + " \\\\")
w("rep64", "\\begin{tabular}{@{}l " + "r" * len(reps) + "@{}}\n\\toprule\nModel & " + " & ".join(PS[p] for p in reps) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: 3-D at two resolutions
p3 = ["heat", "adv_diff", "allen_cahn", "gray_scott", "nagumo", "fitzhugh_nagumo"]
a3 = ["pi_nca", "mc_flux_nca", "bounded_cons_nca", "multiscale_flux_nca", "bounded_multiscale_nca", "plain_nca", "fno"]
rows = []
for res, d in [("$24^3$", R48), ("$32^3$", R64)]:
    D = {p: batchmeans(d, f"bench3d_{p}.json") for p in p3}
    rows.append(f"\\multicolumn{{{len(p3)+1}}}{{@{{}}l}}{{\\emph{{Grid {res}}}}} \\\\")
    for a in a3:
        cells = []
        for p in p3:
            x = D[p][a][0]; best = min(v[0] for v in D[p].values())
            cells.append(f"\\textbf{{{num(x, 2)}}}" if x == best else num(x, 2))
        rows.append(f"{AN[a]} & " + " & ".join(cells) + " \\\\")
    if res == "$24^3$": rows.append("\\midrule")
w("threeD", "\\begin{tabular}{@{}l " + "r" * len(p3) + "@{}}\n\\toprule\nModel & " + " & ".join(PS[p] for p in p3) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: teacher error and cost
t = json.load(open(os.path.join(R48, "teacher_error.json")))["results"]
rows = []
for p in PDES:
    r = t[p]; kind = "closed form" if r["kind"] == "vs_analytic" else "$\\Delta t$ refinement"
    order = r.get("observed_order"); order = "--" if order is None or r["kind"] == "vs_analytic" else f"{order:.2f}"
    if p == "shallow_water": order = "round-off"
    e = r["emulator_s_per_step"]
    rows.append(f"{PN[p]} & {kind} & {num(r['rel_l2'], 2)} & {order} & {1e3*r['solver_s_per_step']:.2f} & {1e3*e['plain_nca']:.2f} & {1e3*e['fno']:.2f} \\\\")
w("teacher", "\\begin{tabular}{@{}l l r r r r r@{}}\n\\toprule\n& & & & \\multicolumn{3}{c}{ms per step, same timing procedure} \\\\\n\\cmidrule(lr){5-7}\n"
  "Phenomenon & Reference & Solver error & Order & Solver & NCA & FNO \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: heat diagnostic panel (10 seeds)
H = F["headline48"]["heat"]
rows = []
for a in sorted([a for a in ORDER], key=lambda a: H[a]["mean"]):
    h = H[a]; lo, hi = h["ci"]
    rows.append(f"{AN[a]} & {h['params']:,} & {num(h['mean'])} & [{num(lo)}, {num(hi)}] & {h['psnr']:.1f} & {h['hf']:.3f} & {sci(h['mass'])} & {h['growth']:.2f} & {h['train_s']:.0f} & {h['infer_ms']:.2f} \\\\")
w("heatpanel", "\\begin{tabular}{@{}l r r c r r r r r r@{}}\n\\toprule\nModel & Params & Error & 95\\% CI & PSNR & HF frac. & Drift & Growth & Train (s) & ms/step \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: stability (guard off), three PDEs
rows = []
sa = ["plain_nca", "pi_nca", "multiscale_flux_nca", "bounded_multiscale_nca", "fno", "resnet", "unet"]
cols = []
for p in ["heat", "cahn_hilliard", "navier_stokes"]:
    cols.append(json.load(open(os.path.join(R48, f"stability_{p}.json")))["results"])
for a in sa:
    c = []
    for R in cols:
        r = R[a]; c += [f"{100*r['failure_rate_final']:.0f}\\%", f"{r['median_survival']:.0f}"]
    rows.append(f"{AN[a]} & " + " & ".join(c) + " \\\\")
r = cols[1]
for a, lab in [("abl_proj_uniform", "MS-PI-NCA + clip + uniform"), ("abl_proj_headroom", "MS-PI-NCA + clip + headroom")]:
    rows.append(f"{lab} & -- & -- & {100*r[a]['failure_rate_final']:.0f}\\% & {r[a]['median_survival']:.0f} & -- & -- \\\\")
w("stability", "\\begin{tabular}{@{}l rr rr rr@{}}\n\\toprule\n& \\multicolumn{2}{c}{Heat} & \\multicolumn{2}{c}{Cahn--Hilliard} & \\multicolumn{2}{c}{Navier--Stokes} \\\\\n"
  "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nModel & Failed & Median survival & Failed & Median survival & Failed & Median survival \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: OOD (16^2), heat and Navier--Stokes, degradation ratios
axes = [("amp_2x", "amplitude $\\times2$"), ("amp_4x", "amplitude $\\times4$"), ("scale_narrow", "narrower features"), ("scale_wide", "wider features"),
        ("spectrum_rough", "rough spectrum"), ("coeff_2x", "coefficient $\\times2$"), ("horizon_4x", "horizon $\\times4$")]
oa = ["plain_nca", "pi_nca", "multiscale_flux_nca", "fno", "resnet", "unet"]
rows = []
for p in ["heat", "navier_stokes"]:
    j = json.load(open(os.path.join(R48, f"ood_{p}.json")))["results"]
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{PN[p]}}}}} \\\\")
    rows.append("\\quad in distribution & " + " & ".join(num(j[a]["in_dist"]["rel_l2_mean"], 2) for a in oa) + " \\\\")
    for k, lab in axes:
        if k not in j[oa[0]]: continue
        vals = [j[a][k]["rel_l2_mean"] for a in oa]; best = min(vals)
        cells = [(f"\\textbf{{{num(v,2)}}}" if v == best else num(v, 2)) for v in vals]
        rows.append(f"\\quad {lab} & " + " & ".join(cells) + " \\\\")
    if p == "heat": rows.append("\\midrule")
w("ood", "\\begin{tabular}{@{}l " + "r" * len(oa) + "@{}}\n\\toprule\nShift & " + " & ".join(AN[a] for a in oa) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: resolution transfer (64^2 run, 600 epochs)
rows = []
for p in ["heat", "allen_cahn", "navier_stokes"]:
    j = json.load(open(os.path.join(R64, f"bench_resolution_{p}.json")))["results"]
    for a in ["plain_nca", "pi_nca", "multiscale_flux_nca", "fno"]:
        r = j[a]; native = float(r["48->48"]); tr = [float(r[f"{g}->48"]) for g in (16, 24, 32)]
        rows.append(f"{PN[p] if a == 'plain_nca' else ''} & {AN[a]} & {num(native, 2)} & " + " & ".join(num(x, 2) for x in tr) + f" & {max(tr)/native:.2f} \\\\")
    if p != "navier_stokes": rows.append("\\midrule")
w("resolution", "\\begin{tabular}{@{}l l r r r r r@{}}\n\\toprule\n& & \\multicolumn{4}{c}{Evaluated at $48^2$, trained at} & \\\\\n\\cmidrule(lr){3-6}\nPhenomenon & Model & $48^2$ & $16^2$ & $24^2$ & $32^2$ & Worst / native \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: rank stability (scaling sweeps), Kendall tau smallest vs largest setting
rows = []
for p in ["heat", "cahn_hilliard", "navier_stokes"]:
    j = json.load(open(os.path.join(R48, f"scaling_{p}.json")))["results"]
    for ax_, lab in [("grid", "grid $24,32,48$"), ("rollout", "train horizon $4,8,12$"), ("epochs", "epochs $300,600,1200$")]:
        V = j[ax_]["values"]; ks = list(V)
        wins = [AN[min(V[k], key=lambda a: V[k][a]["mean"])] for k in ks]
        o1 = sorted(V[ks[0]], key=lambda a: V[ks[0]][a]["mean"]); o2 = sorted(V[ks[-1]], key=lambda a: V[ks[-1]][a]["mean"])
        tau = kendalltau([o1.index(a) for a in o1], [o2.index(a) for a in o1]).statistic
        rows.append(f"{PN[p] if ax_ == 'grid' else ''} & {lab} & {tau:.2f} & " + " / ".join(dict.fromkeys(wins)) + (" (all settings)" if len(set(wins)) == 1 else f" ({', '.join(wins)})") + " \\\\")
w("scaling", "\\begin{tabular}{@{}l l r l@{}}\n\\toprule\nPhenomenon & Axis & Kendall $\\tau$ & Winner \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table: matched PINN comparison
m = json.load(open(os.path.join(R48, "matched_heat.json")))
e, pi, so = m["emulator"], m["pinn"], m["solver"]
def row(name, d, params):
    x = np.asarray(d["per_ic_rel_l2"])
    return f"{name} & {num(float(x.mean()), 3)} & {params} & {d.get('fixed_s', 0):.1f} & {d.get('s_per_ic', 0):.3f} & {d.get('total_s', d.get('fixed_s', 0) + 32 * d.get('s_per_ic', 0)):.1f} \\\\"
print("matched keys", list(e), list(pi), list(so))
w("matched_raw", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_ic_rel_l2"} for k, v in [("emulator", e), ("pinn", pi), ("solver", so)]}, indent=1))
