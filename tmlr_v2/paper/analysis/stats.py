"""All paired statistics quoted in the paper, recomputed from saved per-IC errors.
Usage: python -I stats.py <inputs_dir>   -> writes facts.json next to this script."""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

IN = sys.argv[1]
R48 = os.path.join(IN, "results/results")
RP = os.path.join(IN, "repo/results")
R64 = os.path.join(IN, "gpu_bench/GPU Bench results/results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "facts.json")
rng = np.random.default_rng(0)
PDES = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard", "allen_cahn",
        "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_ic(j, a):
    return np.asarray(j["results"][a]["_per_ic_rel_l2"], float)


def mval(m, k):
    v = m.get(k)
    return v.get("mean") if isinstance(v, dict) else v


def paired(j, a, b):
    """a is the model of interest; ratio = mean(b)/mean(a) (>1 means a better)."""
    x, y = per_ic(j, a), per_ic(j, b)
    d = x - y
    p = float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0
    lo, hi = boot_ci(d)
    return dict(a=a, b=b, mean_a=float(x.mean()), mean_b=float(y.mean()), ratio=float(y.mean() / x.mean()),
                win=float(np.mean(x < y)), p=p, ci_diff=[lo, hi], n=len(x))


def holm(rows):
    order = np.argsort([r["p"] for r in rows]); m = len(rows); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * rows[i]["p"]))
        rows[i]["p_holm"] = run
        rows[i]["sig"] = bool(run < 0.05 and (rows[i]["ci_diff"][0] > 0 or rows[i]["ci_diff"][1] < 0))
    return rows


def table(j):
    out = {}
    for a, m in j["results"].items():
        if "_per_ic_rel_l2" not in m:
            continue
        x = per_ic(j, a)
        out[a] = dict(mean=float(x.mean()), ci=boot_ci(x), median=float(np.median(x)), n=len(x),
                      params=int(mval(m, "params")), mass=mval(m, "conservation_err"),
                      growth=mval(m, "error_growth_ratio"), train_s=mval(m, "train_wall_s"),
                      infer_ms=1e3 * mval(m, "infer_s_per_step"), hf=mval(m, "highfreq_err_frac"),
                      psnr=mval(m, "psnr"),
                      q=[mval(m, k) for k in ("rel_l2_t_q1", "rel_l2_t_half", "rel_l2_t_q3", "rel_l2_t_final")])
    for i, a in enumerate(sorted(out, key=lambda a: out[a]["mean"])):
        out[a]["rank"] = i + 1
    return out


F = {"matrix48": {}, "headline48": {}, "matrix64": {}, "probe24": {}, "tests": {}}
full = {p: load(R48, f"bench_{p}_full.json") for p in PDES}
head = {p: load(R48, f"bench_{p}_headline.json") for p in ["heat", "cahn_hilliard", "navier_stokes"]}
for p, j in full.items():
    F["matrix48"][p] = table(j)
for p, j in head.items():
    F["headline48"][p] = table(j)

# 1. PI-NCA vs standard NCA on all ten phenomena (5-seed matrix), Holm over the ten tests
F["tests"]["pinca_vs_nca"] = holm([dict(pde=p, **paired(full[p], "pi_nca", "plain_nca")) for p in PDES])

# 2. confirmatory comparisons (10-seed runs where available), Holm over the family
claims = [("shallow_water", full, "pi_nca", "fno"), ("shallow_water", full, "mc_flux_nca", "fno"),
          ("shallow_water", full, "pi_nca", "unet"), ("shallow_water", full, "mc_flux_nca", "unet"),
          ("cahn_hilliard", head, "bounded_cons_nca", "resnet"), ("cahn_hilliard", head, "bounded_cons_nca", "fno"),
          ("cahn_hilliard", head, "bounded_multiscale_nca", "resnet"),
          ("cahn_hilliard", head, "bounded_multiscale_nca", "bounded_cons_nca"),
          ("heat", head, "mc_flux_nca", "resnet"), ("heat", head, "mc_flux_nca", "resnet_iso"),
          ("heat", head, "mc_flux_nca", "unet"), ("heat", head, "multiscale_flux_nca", "unet"),
          ("adv_diff", full, "pi_nca", "unet"), ("adv_diff", full, "pi_nca", "resnet"),
          ("adv_diff", full, "pi_nca", "fno"),
          ("navier_stokes", head, "pi_nca", "identity"), ("navier_stokes", head, "plain_nca", "identity"),
          ("navier_stokes", head, "spectral_flux_nca", "fno"), ("navier_stokes", head, "multiscale_flux_nca", "pi_nca")]
F["tests"]["claims"] = holm([dict(pde=p, **paired(src[p], a, b)) for p, src, a, b in claims])

# 3. ablations
abl = {}
for p in ["heat", "nagumo"]:
    j = load(R48, f"bench_{p}_A4.json")
    abl[f"A4_{p}"] = paired(j, "abl_flux", "abl_residual")
    abl[f"A4_{p}"]["mass"] = {a: mval(j["results"][a], "conservation_err") for a in j["results"]}
    abl[f"A4_{p}"]["params"] = {a: int(mval(j["results"][a], "params")) for a in j["results"]}
for p in ["heat", "navier_stokes"]:
    j = load(R48, f"bench_{p}_A5.json")
    abl[f"A5_{p}"] = {a: dict(mean=float(per_ic(j, a).mean()), params=int(mval(j["results"][a], "params"))) for a in j["results"]}
    abl[f"A5_{p}_ms_vs_k3"] = paired(j, "abl_multiscale", "abl_k3")
    abl[f"A5_{p}_k5_vs_k3"] = paired(j, "abl_k5", "abl_k3")
abl["A1_ch"] = paired(head["cahn_hilliard"], "bounded_cons_nca", "pi_nca")
abl["A1_ac"] = paired(full["allen_cahn"], "bounded_cons_nca", "pi_nca")
abl["A1_sw"] = paired(full["shallow_water"], "bounded_cons_nca", "pi_nca")
abl["A1_heat"] = paired(head["heat"], "bounded_cons_nca", "pi_nca")
for p in ["cahn_hilliard", "allen_cahn"]:
    j = load(R48, f"bench_{p}_A7.json")
    abl[f"A7_{p}"] = {a: dict(mean=float(per_ic(j, a).mean()), mass=mval(j["results"][a], "conservation_err")) for a in j["results"]}
    abl[f"A7_{p}_head_vs_none"] = paired(j, "abl_proj_headroom", "abl_proj_none")
    abl[f"A7_{p}_head_vs_unif"] = paired(j, "abl_proj_headroom", "abl_proj_uniform")
    j1 = load(R48, f"bench_{p}_A1.json")
    abl[f"A1ms_{p}"] = paired(j1, "bounded_multiscale_nca", "multiscale_flux_nca")
F["tests"]["ablations"] = abl

# 4. reduced-scale probes (24^2, 250 epochs, 2 seeds): flux head on other backbones, FINN-style, lumped
pr = {}
for p in ["heat", "shallow_water", "cahn_hilliard"]:
    j = load(RP, f"bench_{p}_probe_cpu24.json")
    F["probe24"][p] = table(j)
    rows = [paired(j, f, b) for f, b in [("fno_flux", "fno"), ("resnet_iso_flux", "resnet_iso"),
                                          ("unet_iso_flux", "unet_iso"), ("pi_nca", "plain_nca"),
                                          ("finn", "pi_nca"), ("pi_nca", "pi_nca_lumped"), ("finn", "finn_src")]]
    pr[p] = holm(rows)
    pr[p + "_perfield_mass"] = {a: j["results"][a].get("_per_channel_cons_err")
                                for a in ["pi_nca", "pi_nca_lumped", "plain_nca", "finn"]}
F["tests"]["probe24"] = pr

# 5. 64^2 replication (batch statistics only; that run did not save per-IC errors)
for f in sorted(os.listdir(R64)):
    if f.startswith("bench_") and f.endswith("_full.json"):
        j = json.load(open(os.path.join(R64, f)))
        F["matrix64"][f[6:-10]] = {a: dict(mean=mval(m, "rel_l2"), std=m["rel_l2"].get("std"), n=m["rel_l2"].get("n"),
                                          params=int(mval(m, "params")), mass=mval(m, "conservation_err"))
                                   for a, m in j["results"].items()}
json.dump(F, open(OUT, "w"), indent=1)

for r in F["tests"]["pinca_vs_nca"]:
    print(f"PIvsNCA {r['pde']:16s} {r['mean_a']:.4g} vs {r['mean_b']:.4g} ratio={r['ratio']:.2f} win={r['win']:.2f} pH={r['p_holm']:.2g} sig={r['sig']}")
for r in F["tests"]["claims"]:
    print(f"CLAIM {r['pde']:14s} {r['a']:22s} {r['mean_a']:.4g} vs {r['b']:16s} {r['mean_b']:.4g} win={r['win']:.2f} pH={r['p_holm']:.2g} sig={r['sig']} n={r['n']}")
for k, v in abl.items():
    if isinstance(v, dict) and "p" in v:
        print(f"ABL {k:26s} {v['a']}={v['mean_a']:.4g} {v['b']}={v['mean_b']:.4g} win={v['win']:.2f} p={v['p']:.2g} n={v['n']}")
    else:
        print(f"ABL {k}: {v}")
for p, rows in pr.items():
    if isinstance(rows, list):
        for r in rows:
            print(f"PROBE {p:14s} {r['a']:16s} {r['mean_a']:.4g} vs {r['b']:14s} {r['mean_b']:.4g} ratio={r['ratio']:.2f} win={r['win']:.2f} pH={r['p_holm']:.2g} sig={r['sig']} n={r['n']}")
    else:
        print("MASS", p, rows)
