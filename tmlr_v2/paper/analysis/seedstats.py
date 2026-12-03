"""Seed-aware re-analysis of every quoted comparison.

The unit of replication for "architecture A beats architecture B" is the training seed: the
8 evaluation ICs of one seed share one trained network (and, here, one IC draw, key
seed+10000). Per-IC errors are stored seed-major, so they reshape to (seeds, ICs).

For each comparison we report
  * per-seed mean errors and the per-seed paired difference,
  * k/n: number of seeds on which A has the lower mean error,
  * a hierarchical paired bootstrap 95% interval for the mean relative difference
    (resample seeds with replacement, then ICs within each drawn seed),
  * an exact two-sided sign-flip permutation test on the per-seed mean differences
    (all 2^n sign patterns), Holm-corrected within a declared family.
With n=5 seeds the smallest attainable two-sided p is 2/32 = 0.0625; with n=10 it is 2/1024.
Usage: python -I seedstats.py <inputs_dir>  -> seedfacts.json
"""
import itertools, json, os, sys
import numpy as np

IN = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
R48 = os.path.join(IN, "results/results"); RP = os.path.join(IN, "repo/results")
rng = np.random.default_rng(0)
PDES = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard", "allen_cahn",
        "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]


def load(d, n):
    return json.load(open(os.path.join(d, n)))


def mat(j, a):
    x = np.asarray(j["results"][a]["_per_ic_rel_l2"], float)
    s = len(j["seeds"])
    return x.reshape(s, -1)


def signflip_p(d):
    n = len(d); obs = abs(d.mean())
    if n <= 16:
        pats = np.array(list(itertools.product([1, -1], repeat=n)))
    else:
        pats = rng.choice([1, -1], size=(100000, n))
    null = np.abs((pats * d).mean(1))
    return float(np.mean(null >= obs - 1e-15))


def hboot(A, B, n=10000):
    """Hierarchical bootstrap of mean(B)/mean(A) - 1 (relative excess error of B over A)."""
    s, m = A.shape
    si = rng.integers(0, s, (n, s))
    ii = rng.integers(0, m, (n, s, m))
    a = A[si[..., None], ii].mean((1, 2)); b = B[si[..., None], ii].mean((1, 2))
    r = b / a
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def compare(j, a, b, label=None, jb=None):
    A, B = mat(j, a), mat(jb or j, b)
    ma, mb = A.mean(1), B.mean(1)
    d = mb - ma
    lo, hi = hboot(A, B)
    return dict(label=label, a=a, b=b, n_seeds=len(ma), mean_a=float(A.mean()), mean_b=float(B.mean()),
                sd_a=float(ma.std(ddof=1)), sd_b=float(mb.std(ddof=1)),
                ratio=float(B.mean() / A.mean()), ratio_ci=[lo, hi],
                k=int(np.sum(d > 0)), seeds_a=ma.tolist(), seeds_b=mb.tolist(),
                p_seed=signflip_p(d))


def holm(rows):
    order = np.argsort([r["p_seed"] for r in rows]); m = len(rows); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * rows[i]["p_seed"]))
        rows[i]["p_holm"] = run
    return rows


S = {}
full = {p: load(R48, f"bench_{p}_full.json") for p in PDES}
head = {p: load(R48, f"bench_{p}_headline.json") for p in ["heat", "cahn_hilliard", "navier_stokes"]}

# Family 1: PI-NCA vs NCA, ten phenomena
S["vsnca"] = holm([dict(pde=p, **compare(full[p], "pi_nca", "plain_nca")) for p in PDES])

# Family 2: matched head swap (the controlled attribution)
S["headswap"] = holm([dict(pde=p, **compare(load(R48, f"bench_{p}_A4.json"), "abl_flux", "abl_residual"))
                      for p in ["heat", "nagumo"]])

# Family 3: comparisons quoted in the results text (declared after the fact; Holm over all)
claims = [("shallow_water", full, "pi_nca", "fno"), ("shallow_water", full, "mc_flux_nca", "fno"),
          ("shallow_water", full, "pi_nca", "unet"), ("shallow_water", full, "mc_flux_nca", "unet"),
          ("shallow_water", full, "pi_nca", "resnet_iso"),
          ("cahn_hilliard", head, "bounded_cons_nca", "resnet"), ("cahn_hilliard", head, "bounded_cons_nca", "fno"),
          ("cahn_hilliard", head, "bounded_multiscale_nca", "resnet"),
          ("cahn_hilliard", head, "bounded_multiscale_nca", "bounded_cons_nca"),
          ("heat", head, "mc_flux_nca", "resnet"), ("heat", head, "mc_flux_nca", "resnet_iso"),
          ("heat", head, "mc_flux_nca", "unet"), ("heat", head, "multiscale_flux_nca", "unet"),
          ("heat", head, "pi_nca", "resnet_iso"),
          ("adv_diff", full, "pi_nca", "unet"), ("adv_diff", full, "pi_nca", "resnet"),
          ("adv_diff", full, "pi_nca", "resnet_iso"), ("adv_diff", full, "pi_nca", "fno"),
          ("navier_stokes", head, "pi_nca", "identity"), ("navier_stokes", head, "plain_nca", "identity"),
          ("navier_stokes", head, "spectral_flux_nca", "fno"), ("navier_stokes", head, "multiscale_flux_nca", "pi_nca")]
S["claims"] = holm([dict(pde=p, **compare(src[p], a, b)) for p, src, a, b in claims])

# Family 4: projection / bound handling
abl = [("cahn_hilliard", head["cahn_hilliard"], "bounded_cons_nca", "pi_nca"),
       ("allen_cahn", full["allen_cahn"], "bounded_cons_nca", "pi_nca"),
       ("heat", head["heat"], "bounded_cons_nca", "pi_nca"),
       ("shallow_water", full["shallow_water"], "bounded_cons_nca", "pi_nca")]
rows = [dict(pde=p, **compare(j, a, b)) for p, j, a, b in abl]
a7 = load(R48, "bench_cahn_hilliard_A7.json"); a1 = load(R48, "bench_cahn_hilliard_A1.json")
rows += [dict(pde="cahn_hilliard", **compare(a7, "abl_proj_headroom", "abl_proj_none")),
         dict(pde="cahn_hilliard", **compare(a7, "abl_proj_headroom", "abl_proj_uniform")),
         dict(pde="cahn_hilliard", **compare(a1, "bounded_multiscale_nca", "multiscale_flux_nca"))]
for p in ["heat", "navier_stokes"]:
    j = load(R48, f"bench_{p}_A5.json")
    rows += [dict(pde=p, **compare(j, "abl_multiscale", "abl_k3")), dict(pde=p, **compare(j, "abl_k5", "abl_k3"))]
S["ablations"] = holm(rows)

# Seed dispersion: per-seed mean errors for every model on every phenomenon (main matrix)
S["seed_cv"] = {p: {a: dict(mean=float(mat(j, a).mean()), sd=float(mat(j, a).mean(1).std(ddof=1)),
                             seeds=mat(j, a).mean(1).tolist())
                    for a in j["results"] if "_per_ic_rel_l2" in j["results"][a]} for p, j in full.items()}

# Replicate runs of the identical 4,576-parameter flux architecture on heat (same seeds 0-4,
# different parameter-initialisation streams because the layer names differ)
rep = {"main matrix (PI-NCA)": mat(full["heat"], "pi_nca"),
       "confirmation run, seeds 0-4": mat(head["heat"], "pi_nca")[:5],
       "head-swap study (flux head)": mat(load(R48, "bench_heat_A4.json"), "abl_flux"),
       "perception study (3x3)": mat(load(R48, "bench_heat_A5.json"), "abl_k3")}
S["replicates_heat"] = {k: dict(seeds=v.mean(1).tolist(), mean=float(v.mean())) for k, v in rep.items()}

# Reduced-scale probes: two seeds -> descriptive only (k/2 and per-seed values, no p-values)
pr = {}
for p in ["heat", "shallow_water", "cahn_hilliard"]:
    j = load(RP, f"bench_{p}_probe_cpu24.json")
    pr[p] = [compare(j, f, b) for f, b in [("fno_flux", "fno"), ("resnet_iso_flux", "resnet_iso"),
                                            ("unet_iso_flux", "unet_iso"), ("pi_nca", "plain_nca"),
                                            ("finn", "pi_nca"), ("pi_nca", "pi_nca_lumped"), ("finn", "finn_src")]]
S["probe24"] = pr
json.dump(S, open(os.path.join(HERE, "seedfacts.json"), "w"), indent=1)

fmt = lambda r: (f"{r.get('pde',''):14s} {r['a']:22s} {r['mean_a']:.4g}±{r['sd_a']:.2g} vs {r['b']:20s} {r['mean_b']:.4g}±{r['sd_b']:.2g} "
                 f"ratio {r['ratio']:.2f} [{r['ratio_ci'][0]:.2f},{r['ratio_ci'][1]:.2f}] k={r['k']}/{r['n_seeds']} p={r['p_seed']:.3g} pH={r.get('p_holm', float('nan')):.3g}")
for fam in ["vsnca", "headswap", "claims", "ablations"]:
    print(f"--- {fam}")
    for r in S[fam]: print(fmt(r))
print("--- replicates heat"); [print(k, np.round(v["seeds"], 5), round(v["mean"], 5)) for k, v in S["replicates_heat"].items()]
print("--- probes (2 seeds)")
for p, rows in pr.items():
    for r in rows: print(p, r["a"], r["b"], f"ratio {r['ratio']:.2f} k={r['k']}/2", np.round(r["seeds_a"], 4), np.round(r["seeds_b"], 4))
