"""LaTeX tables for the review experiments, from reviewfacts.json (written by review_stats.py).

python review_tables.py <reviewfacts.json> <paper/analysis/tables dir>
"""
import json, os, sys

F = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
NAME = {"pi_nca": "PI-NCA", "finn": "FINN-style", "fno": "FNO", "fno_flux": "FNO + flux head",
        "resnet_iso": "ResNet-S", "resnet_iso_flux": "ResNet-S + flux head", "unet_iso": "U-Net-S",
        "unet_iso_flux": "U-Net-S + flux head", "resid_meanproj": "Mean-projected residual",
        "pi_nca_lumped": "Lumped control", "bounded_cons_nca": "PI-NCA+B",
        "bounded_multiscale_nca": "MS-PI-NCA+B", "pi_nca_lim": "PI-NCA + limiter",
        "ms_pi_nca_lim": "MS-PI-NCA + limiter", "plain_nca": "NCA", "resnet": "ResNet", "unet": "U-Net",
        "mc_flux_nca": "MC-PI-NCA", "fno_small": "FNO-S", "multiscale_flux_nca": "MS-PI-NCA", "identity": "Identity", "spectral_flux_nca": "SF-PI-NCA",
        "abl_proj_uniform": "MS-PI-NCA + clip + uniform", "abl_proj_headroom": "MS-PI-NCA + clip + headroom"}
PDE = {"shallow_water": "Shallow water", "cahn_hilliard": "Cahn--Hilliard", "heat": "Heat",
       "adv_diff": "Adv.--diff.", "navier_stokes": "Navier--Stokes"}


def nm(a):
    for suf, txt in (("_cliprest", " + clip + restore"), ("_clip", " + clip")):
        if a.endswith(suf):
            return NAME.get(a[:-len(suf)], a[:-len(suf)]) + txt
    return NAME.get(a, a)


def num(x):
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        m, e = f"{x:.1e}".split("e")
        return f"${m}\\!\\times\\!10^{{{int(e)}}}$"
    return f"{x:#.3g}".rstrip(".")


def pf(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def ratio(r):
    lo, hi = r["ratio_ci"]
    s = f"{r['ratio']:.2f} [{lo:.2f}, {hi:.2f}]"
    return f"\\textbf{{{s}}}" if lo > 1 or hi < 1 else s


def cmp_rows(rows, with_pde=True):
    out = []
    for r in rows:
        cells = ([PDE[r["pde"]]] if with_pde else []) + [
            nm(r["a"]), f"{num(r['mean_a'])}\\,$\\pm$\\,{num(r['sd_a'])}", nm(r["b"]),
            f"{num(r['mean_b'])}\\,$\\pm$\\,{num(r['sd_b'])}", ratio(r), f"{r['k']}/{r['n_seeds']}",
            pf(r["p_seed"])]
        out.append(" & ".join(cells) + " \\\\")
    return out


def write(name, body):
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8").write(body + "\n")
    print("wrote", name)


HEAD = ("\\begin{tabular}{@{}l l r l r r c r@{}}\n\\toprule\n"
        "Phenomenon & Model A & Error A & Model B & Error B & B / A [95\\% CI] & Seeds A$<$B & "
        "$p_{\\mathrm{seed}}$ \\\\\n\\midrule\n")
END = "\\bottomrule\n\\end{tabular}"

if F.get("controls"):
    write("review_controls", HEAD + "\n".join(cmp_rows(F["controls"])) + "\n" + END)

if F.get("bounds"):
    rows = sorted(F["bounds"].items(), key=lambda kv: kv[1]["mean"])
    body = ("\\begin{tabular}{@{}l r r r@{}}\n\\toprule\nModel & Params & Error (5 seeds) & "
            "Drift $|\\Delta m|$ \\\\\n\\midrule\n" +
            "\n".join(f"{nm(a)} & {v['params']:,} & {num(v['mean'])}\\,$\\pm$\\,{num(v['sd'])} & "
                      f"{num(v['drift'])} \\\\" for a, v in rows) + "\n" + END)
    write("review_bounds", body)
    write("review_bounds_cmp", HEAD.replace("Phenomenon & ", "").replace("{@{}l l r", "{@{}l r")
          + "\n".join(cmp_rows(F["bounds_cmp"], with_pde=False)) + "\n" + END)

if F.get("more_seeds"):
    write("review_seeds", HEAD + "\n".join(cmp_rows(F["more_seeds"])) + "\n" + END)

if F.get("sweep"):
    keys = [k for k in ["0.001:constant", "0.003:constant", "0.001:cosine"] if any(k in s for m in F["sweep"].values() for s in m.values())]
    lab = {"0.001:constant": "$10^{-3}$ const.\\ (paper)", "0.003:constant": "$3\\times10^{-3}$ const.",
           "0.001:cosine": "$10^{-3}$ cosine"}
    L = ["\\begin{tabular}{@{}l l " + "r " * len(keys) + "r@{}}", "\\toprule",
         "Phenomenon & Model & " + " & ".join(lab[k] for k in keys) + " & Best / paper \\\\", "\\midrule"]
    for pde, models in F["sweep"].items():
        for a, s in sorted(models.items(), key=lambda kv: kv[1].get("0.001:constant", 9)):
            vals = [s.get(k) for k in keys]
            best = min(v for v in vals if v is not None)
            cells = [f"\\textbf{{{num(v)}}}" if v == best else (num(v) if v is not None else "--") for v in vals]
            L.append(f"{PDE[pde]} & {nm(a)} & " + " & ".join(cells) + f" & {best / s['0.001:constant']:.2f} \\\\")
    write("review_sweep", "\n".join(L + [END]))

if F.get("tuned"):
    rows = []
    hi = " ($3\\times10^{-3}$)"
    for r in F["tuned"]:
        r = dict(r, a=r["a"].replace("@3e-3", ""))
        # self / vs_identity: A at 3e-3; both: A and B at 3e-3; best: each at its better setting
        line = cmp_rows([r])[0]
        if r["kind"] in ("self", "vs_identity", "both"):
            line = line.replace(" & " + nm(r["a"]) + " & ", " & " + nm(r["a"]) + hi + " & ", 1)
        if r["kind"] == "both":
            line = line.replace(" & " + nm(r["b"]) + " & ", " & " + nm(r["b"]) + hi + " & ", 1)
        rows.append(line)
    write("review_tuned", HEAD + "\n".join(rows) + "\n" + END)

if F.get("stress"):
    rows = [(a, v) for a, v in F["stress"].items() if "clip" in a or a.endswith("_lim") or a == "bounded_cons_nca"]
    body = ("\\begin{tabular}{@{}l r r r@{}}\n\\toprule\nModel & Failed (of 8) & Median survival & "
            "Out-of-range cells \\\\\n\\midrule\n" +
            "\n".join(f"{nm(a)} & {round(v['fail'] * 8)} & {v['median']:.0f}/96 & {100 * v['out_of_range']:.1f}\\% \\\\"
                      for a, v in rows) + "\n" + END)
    write("review_stress", body)
