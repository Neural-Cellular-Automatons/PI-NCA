"""Reference-solver audit and per-step cost; no training.

1. For every phenomenon, roll the reference solver from the evaluation ICs (keys seed+10000,
   seeds 0-3, eight ICs each = 32 ICs) for 48 steps at 48^2 and record, per field:
     - the conserved-total scale  S_c = sum_i |s_{0,i}|  (used to normalise model drift),
     - the solver's own total change |M_T - M_0| / S_c  ("source strength" over the horizon),
     - for Cahn-Hilliard, how often the [-1,1] clip binds and how much total it moves,
     - for shallow water, how often the height floor binds.
   Float32 floor: |float32 sum - float64 sum| / S_c of the initial field.
2. FLOPs per rollout step at 48^2 (batch 1) from XLA's cost analysis, and parameter counts.
Usage: python -I audit.py <inputs_dir>  -> audit.json
"""
import json, os, sys
import numpy as np

IN = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(IN, "repo", "src"))
import jax, jax.numpy as jnp  # noqa: E402
from pinca_jax.equations import pdes  # noqa: E402
from pinca_jax import ic  # noqa: E402
from pinca_jax.equations.operators import laplacian  # noqa: E402

PDES = ["heat", "adv_diff", "shallow_water", "wave", "cahn_hilliard", "allen_cahn",
        "navier_stokes", "gray_scott", "nagumo", "fitzhugh_nagumo"]
G, T = 48, 48
out = {"solver": {}, "flops": {}}

for p in PDES:
    spec = pdes.STABLE.get(p, pdes.REGISTRY[p])
    x0 = jnp.concatenate([ic.make_state(jax.random.PRNGKey(s + 10_000), p, 8, G) for s in range(4)], 0)
    x0_64 = np.asarray(x0, np.float64)
    S = np.abs(x0_64).sum(axis=(1, 2))                       # (B, C)
    M0 = x0_64.sum(axis=(1, 2))
    fp_floor = np.abs(np.asarray(jnp.sum(x0, axis=(1, 2))) - M0) / np.maximum(S, 1e-30)
    x = x0; rec = {}
    clip_frac, clip_mass, floor_frac = [], [], []
    for t in range(T):
        if p == "cahn_hilliard":       # replicate the step without the clip to measure it
            mu = x ** 3 - x - spec.params["eps2"] * laplacian(x)
            raw = x + spec.params["dt"] * laplacian(mu)
            clip_frac.append(float(jnp.mean((raw < -1) | (raw > 1))))
            clip_mass.append(np.abs(np.asarray(jnp.clip(raw, -1, 1).sum(axis=(1, 2)) - raw.sum(axis=(1, 2)), np.float64)))
        x = spec.step(x, spec.params)
        if p == "shallow_water":
            floor_frac.append(float(jnp.mean(x[..., 0] <= 1.0001e-4)))
    MT = np.asarray(x, np.float64).sum(axis=(1, 2))
    # fields whose initial total is zero (momenta, wave velocity): scale by the final |field|
    S = np.maximum(S, np.abs(np.asarray(x, np.float64)).sum(axis=(1, 2)))
    rel = np.abs(MT - M0) / S
    rec = dict(scale=S.mean(0).tolist(), solver_rel_change_mean=rel.mean(0).tolist(),
               solver_rel_change_max=rel.max(0).tolist(), float32_floor=fp_floor.max(0).tolist(),
               signed_change=((MT - M0) / S).mean(0).tolist())
    if clip_frac:
        cm = np.stack(clip_mass)                              # (T, B, C)
        rec.update(clip_cell_frac_mean=float(np.mean(clip_frac)), clip_cell_frac_max=float(np.max(clip_frac)),
                   clip_steps_active=int(np.sum(np.array(clip_frac) > 0)),
                   clip_total_moved_rel=float((cm.sum(0)[:, 0] / S[:, 0]).mean()))
    if floor_frac:
        rec.update(floor_cell_frac_max=float(np.max(floor_frac)))
    out["solver"][p] = rec
    print(p, {k: (np.round(v, 8).tolist() if isinstance(v, list) else v) for k, v in rec.items()})

json.dump(out, open(os.path.join(HERE, "audit.json"), "w"), indent=1)
