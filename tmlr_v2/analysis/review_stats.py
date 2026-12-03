"""Seed-level statistics for the review experiments (same estimators as paper/analysis/seedstats.py).

python review_stats.py <orig_results_dir> <new_results_json> <stress_json> <out.json>
  orig_results_dir : the paper's results/results (read only)
  new_results_json : decoded payload from review_extract.py (file name -> compact record)
"""
import itertools, json, os, sys
import numpy as np

ORIG, NEW, STRESS, OUT = sys.argv[1:5]
rng = np.random.default_rng(0)


def load_orig(name):
    j = json.load(open(os.path.join(ORIG, name)))
    return {"seeds": j["seeds"], "results": {a: {"per_ic": r["_per_ic_rel_l2"],
                                                 "drift": r["conservation_drift_final"]["mean"],
                                                 "params": int(r["params"]["mean"])}
                                             for a, r in j["results"].items() if "error" not in r}}


NEWJ = json.load(open(NEW))


def new(name):
    return NEWJ[name]


def mat(src, a):
    x = np.asarray(src["results"][a]["per_ic"], float)
    return x.reshape(len(src["seeds"]), -1)


def stack(*parts):
    """Concatenate seed blocks of one model from several result files -> (seeds, ICs)."""
    return np.concatenate([mat(s, a) for s, a in parts], axis=0)


def signflip_p(d):
    n = len(d); obs = abs(d.mean())
    pats = (np.array(list(itertools.product([1, -1], repeat=n))) if n <= 16
            else rng.choice([1, -1], size=(100000, n)))
    return float(np.mean(np.abs((pats * d).mean(1)) >= obs - 1e-15))


def hboot(A, B, n=10000):
    s, m = A.shape
    si = rng.integers(0, s, (n, s)); ii = rng.integers(0, m, (n, s, m))
    a = A[si[..., None], ii].mean((1, 2)); b = B[si[..., None], ii].mean((1, 2))
    r = b / a
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def cmp(A, B, a, b, **kw):
    """A, B: (seeds, ICs) on the same seeds and ICs. ratio = mean(B)/mean(A) (>1: A better)."""
    ma, mb = A.mean(1), B.mean(1); d = mb - ma
    lo, hi = hboot(A, B)
    return dict(a=a, b=b, n_seeds=len(ma), mean_a=float(A.mean()), mean_b=float(B.mean()),
                sd_a=float(ma.std(ddof=1)), sd_b=float(mb.std(ddof=1)),
                ratio=float(B.mean() / A.mean()), ratio_ci=[lo, hi], k=int(np.sum(d > 0)),
                p_seed=signflip_p(d), **kw)


def first(src, k):
    """The first k seeds of a result file (seed-major per-IC lists)."""
    n_ic = len(next(iter(src["results"].values()))["per_ic"]) // len(src["seeds"])
    return {"seeds": src["seeds"][:k],
            "results": {a: {**r, "per_ic": r["per_ic"][:k * n_ic]} for a, r in src["results"].items()}}


F = {}
sw_full, ch_head10 = load_orig("bench_shallow_water_full.json"), load_orig("bench_cahn_hilliard_headline.json")
ch_head = first(ch_head10, 5)   # the T4 runs on Cahn-Hilliard used seeds 0-4 of the ten-seed group
heat_head, ad_full = load_orig("bench_heat_headline.json"), load_orig("bench_adv_diff_full.json")
ns_head = load_orig("bench_navier_stokes_headline.json")
ORIGF = {"shallow_water": sw_full, "cahn_hilliard": ch_head, "heat": heat_head, "adv_diff": ad_full,
         "navier_stokes": ns_head}

# ---- 0. hardware check: same cell, original GPU vs this run
if "bench_shallow_water_colabcheck.json" in NEWJ:
    c = new("bench_shallow_water_colabcheck.json")
    F["hwcheck"] = dict(orig=mat(sw_full, "pi_nca")[:2].mean(1).tolist(),
                        new=mat(c, "pi_nca").mean(1).tolist())

# ---- 1. full-protocol conservative controls on SW (5 seeds) and CH (10 seeds)
F["controls"] = []
for pde, tag, base in (("shallow_water", "review", sw_full), ("cahn_hilliard", "review5", ch_head)):
    name = f"bench_{pde}_{tag}.json"
    if name not in NEWJ:
        continue
    n = new(name)
    have = lambda a: a in n["results"] and "per_ic" in n["results"][a]
    pairs = [("finn", n, "pi_nca", base, "FINN-style vs PI-NCA"),
             ("fno_flux", n, "fno", base, "flux head on FNO"),
             ("resnet_iso_flux", n, "resnet_iso", base, "flux head on ResNet-S"),
             ("unet_iso_flux", n, "unet_iso", base, "flux head on U-Net-S"),
             ("pi_nca", base, "resid_meanproj", n, "divergence vs per-field projection"),
             ("resid_meanproj", n, "pi_nca_lumped", n, "per-field vs lumped projection"),
             ("pi_nca", base, "pi_nca_lumped", n, "PI-NCA vs lumped")]
    if pde == "cahn_hilliard":
        # one field: the lumped and per-field projections are the same model, so drop those rows
        pairs = [p for p in pairs if "lumped" not in p[4]]
        pairs += [("bounded_multiscale_nca", base, "finn", n, "MS-PI-NCA+B vs FINN-style"),
                  ("bounded_cons_nca", base, "finn", n, "PI-NCA+B vs FINN-style")]
    for a, sa, b, sb, lab in pairs:
        if (sa is n and not have(a)) or (sb is n and not have(b)):
            continue
        F["controls"].append(dict(pde=pde, label=lab, **cmp(mat(sa, a), mat(sb, b), a, b)))
    F.setdefault("control_rows", {})[pde] = {
        a: dict(mean=float(mat(n, a).mean()), sd=float(mat(n, a).mean(1).std(ddof=1)),
                params=n["results"][a]["params"], drift=n["results"][a]["drift"])
        for a in n["results"] if have(a)}

# ---- 2. Cahn-Hilliard bound handling (10 seeds, headline group)
rows = {}
for name in ("bench_cahn_hilliard_bounds5.json", "bench_cahn_hilliard_bounds5_b16.json",
             "bench_cahn_hilliard_bounds5_fno.json"):
    if name in NEWJ:
        n = new(name)
        for a, r in n["results"].items():
            if "per_ic" in r:
                rows[a] = dict(src=n, drift=r["drift"], params=r["params"])
F["bounds"] = {a: dict(mean=float(mat(v["src"], a).mean()), sd=float(mat(v["src"], a).mean(1).std(ddof=1)),
                       drift=v["drift"], params=v["params"]) for a, v in rows.items()}
F["bounds_cmp"] = []
for b in ("plain_nca", "resnet", "resnet_iso", "unet", "unet_iso", "fno", "fno_small"):
    for suf in ("_clip", "_cliprest"):
        if b + suf in rows:
            F["bounds_cmp"].append(dict(label=f"{b}{suf} vs {b}",
                                        **cmp(mat(rows[b + suf]["src"], b + suf), mat(ch_head, b), b + suf, b)))
            for best in ("bounded_multiscale_nca", "bounded_cons_nca"):
                F["bounds_cmp"].append(dict(label=f"{best} vs {b}{suf}",
                                            **cmp(mat(ch_head, best), mat(rows[b + suf]["src"], b + suf),
                                                  best, b + suf)))
for lim, ref in (("pi_nca_lim", "bounded_cons_nca"), ("ms_pi_nca_lim", "bounded_multiscale_nca")):
    if lim in rows:
        F["bounds_cmp"].append(dict(label=f"{ref} vs {lim}",
                                    **cmp(mat(ch_head, ref), mat(rows[lim]["src"], lim), ref, lim)))

# ---- 3. more seeds on the close comparisons
F["more_seeds"] = []
ext = [("heat", heat_head, "bench_heat_seeds20.json", "bench_heat_seeds20_b16.json",
        [("mc_flux_nca", "resnet"), ("mc_flux_nca", "resnet_iso"), ("mc_flux_nca", "unet"),
         ("multiscale_flux_nca", "unet"), ("pi_nca", "resnet_iso")]),
       ("cahn_hilliard", ch_head10, "bench_cahn_hilliard_seeds20.json", None,
        [("bounded_multiscale_nca", "bounded_cons_nca")])]
for pde, base, n1, n2, pairs in ext:
    if n1 not in NEWJ:
        continue
    srcs = [new(n1)] + ([new(n2)] if n2 and n2 in NEWJ else [])

    def full_mat(a):
        for s in srcs:
            if a in s["results"] and "per_ic" in s["results"][a]:
                return stack((base, a), (s, a))
        return None
    for a, b in pairs:
        A, B = full_mat(a), full_mat(b)
        if A is not None and B is not None:
            F["more_seeds"].append(dict(pde=pde, **cmp(A, B, a, b)))

# ---- 4. learning-rate / schedule sweep (seeds 0-1); the paper recipe is the original matrix
sweep = {}
for name, n in NEWJ.items():
    if "_sweep_" not in name:
        continue
    pde = name[len("bench_"):name.index("_sweep_")]
    key = f"{n['lr']:g}:{n['schedule']}"
    for a, r in n["results"].items():
        if "per_ic" in r:
            sweep.setdefault(pde, {}).setdefault(a, {})[key] = float(mat(n, a).mean())
for pde, models in sweep.items():
    for a in models:
        models[a]["0.001:constant"] = float(mat(ORIGF[pde], a)[1].mean())   # seed 1, as the sweep
F["sweep"] = sweep

# ---- 4b. tuned learning rate (3e-3) at five seeds, against the shared recipe on the same seeds
tuned = {}
for name, n in NEWJ.items():
    if "_tuned5" in name:
        pde = name[len("bench_"):name.index("_tuned5")]
        for a, r in n["results"].items():
            if "per_ic" in r:
                tuned.setdefault(pde, {})[a] = mat(n, a)
F["tuned"] = []
for pde, models in tuned.items():
    base = ORIGF[pde]
    for a, M in models.items():           # each model: tuned vs its own shared-recipe run
        F["tuned"].append(dict(pde=pde, kind="self", **cmp(M, mat(base, a)[:5], a + "@3e-3", a)))
    pairs = {"cahn_hilliard": [("bounded_cons_nca", "resnet"), ("bounded_multiscale_nca", "resnet"),
                               ("bounded_cons_nca", "fno"), ("bounded_multiscale_nca", "fno")],
             "adv_diff": [("pi_nca", "unet")]}.get(pde, [])
    for a, b in pairs:                    # each model at its better setting (lower five-seed mean)
        A = min([M for M in (models.get(a), mat(base, a)[:5]) if M is not None], key=lambda M: M.mean())
        Bm = min([M for M in (models.get(b), mat(base, b)[:5]) if M is not None], key=lambda M: M.mean())
        F["tuned"].append(dict(pde=pde, kind="best", **cmp(A, Bm, a, b)))

# ---- 4c. added after the first draft; kept last so earlier bootstrap draws are unchanged
# limiter models against the strongest clipped baselines and the FINN-style network (seeds 0-4)
fin = new("bench_cahn_hilliard_review5.json") if "bench_cahn_hilliard_review5.json" in NEWJ else None
for lim in ("pi_nca_lim", "ms_pi_nca_lim"):
    for b in ("resnet_cliprest", "unet_cliprest"):
        if lim in rows and b in rows:
            F["bounds_cmp"].append(dict(label=f"{lim} vs {b}", **cmp(mat(rows[lim]["src"], lim),
                                                                     mat(rows[b]["src"], b), lim, b)))
    if lim in rows and fin is not None:
        F["bounds_cmp"].append(dict(label=f"{lim} vs finn", **cmp(mat(rows[lim]["src"], lim),
                                                                  mat(fin, "finn"), lim, "finn")))
# both models at 3e-3 (Cahn-Hilliard)
ch_t = tuned.get("cahn_hilliard", {})
for a, b in (("bounded_cons_nca", "resnet"), ("bounded_multiscale_nca", "resnet")):
    if a in ch_t and b in ch_t:
        F["tuned"].append(dict(pde="cahn_hilliard", kind="both", **cmp(ch_t[a], ch_t[b], a, b)))
# Navier-Stokes at 3e-3, ten seeds (two five-seed halves), against the identity floor and own recipe
ns_parts = [new(f) for f in ("bench_navier_stokes_tuned10a.json", "bench_navier_stokes_tuned10b.json") if f in NEWJ]
if len(ns_parts) == 2:
    for a in ("plain_nca", "pi_nca"):
        M = stack(*[(p, a) for p in ns_parts])
        F["tuned"].append(dict(pde="navier_stokes", kind="self", **cmp(M, mat(ns_head, a), a + "@3e-3", a)))
        F["tuned"].append(dict(pde="navier_stokes", kind="vs_identity", **cmp(M, mat(ns_head, "identity"),
                                                                                a + "@3e-3", "identity")))

# ---- 5. guard-free stress (local CPU run, same settings as the paper's stress group)
if os.path.exists(STRESS):
    s = json.load(open(STRESS))
    F["stress"] = {a: dict(fail=r["failure_rate_final"], median=r["median_survival"],
                           out_of_range=r["bounded_violation_frac"], params=r["params"])
                   for a, r in s["results"].items()}

json.dump(F, open(OUT, "w"), indent=1)
print("wrote", OUT, {k: (len(v) if hasattr(v, "__len__") else v) for k, v in F.items()})
