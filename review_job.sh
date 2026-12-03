#!/usr/bin/env bash
# Review experiments: ONLY the runs the paper lacks, main protocol (48^2, 1200 steps,
# batch 32 -- the full ResNet at batch 16, as in the original matrix -- K=12, 48 eval).
# Ordered by priority; every bench_all call resumes per (pde, arch) cell.
set -u
cd "$(dirname "$0")"
export PYTHONPATH=src
PY=${PY:-python}
# --allow-cpu only lifts the GPU-only guard so the run can use a TPU; the device is recorded.
B="$PY -u -m pinca_jax.bench_all --group special --epochs 1200 --grid 48 --rollout 12 --eval 48 ${ALLOW:-}"
run() { echo "=== $(date +%T) $*"; $B "$@"; }

# 0. hardware check: two seeds of a cell that already exists in the paper
run --batch 32 --pdes shallow_water --archs pi_nca --seeds 2 --tag colabcheck

# 1. FINN-style, flux head on CNN/FNO backbones, per-field mean-projected residual, lumped
P2=finn,resnet_iso_flux,unet_iso_flux,resid_meanproj,pi_nca_lumped,fno_flux
run --batch 32 --pdes shallow_water --archs $P2 --seeds 5 --tag review
run --batch 32 --pdes cahn_hilliard --archs $P2 --seeds 10 --tag reviewh

# 2. Cahn-Hilliard bound handling: clipped / clipped+restored unconstrained baselines,
#    and a local flux limiter instead of the global restoration (ten seeds, as headline)
P3=pi_nca_lim,ms_pi_nca_lim,plain_nca_clip,plain_nca_cliprest,resnet_iso_clip,resnet_iso_cliprest,unet_iso_clip,unet_iso_cliprest,fno_small_clip,fno_small_cliprest,unet_clip,unet_cliprest,fno_clip,fno_cliprest
run --batch 32 --pdes cahn_hilliard --archs $P3 --seeds 10 --tag bounds
run --batch 16 --pdes cahn_hilliard --archs resnet_clip,resnet_cliprest --seeds 10 --tag bounds_b16

# 3. more seeds for the comparisons that are currently close
run --batch 32 --pdes adv_diff --archs pi_nca,fno --seeds 5 --seed-start 5 --tag seeds10
run --batch 32 --pdes heat --archs mc_flux_nca,multiscale_flux_nca,pi_nca,resnet_iso,unet --seeds 10 --seed-start 10 --tag seeds20
run --batch 16 --pdes heat --archs resnet --seeds 10 --seed-start 10 --tag seeds20_b16
run --batch 32 --pdes cahn_hilliard --archs bounded_multiscale_nca,bounded_cons_nca --seeds 10 --seed-start 10 --tag seeds20

# 4. equal-opportunity learning-rate / schedule sweep (seeds 0-1) for every model in the
#    seed-level comparisons; the paper recipe (1e-3, constant) is the main matrix itself
declare -A S=(
  [shallow_water]=pi_nca,mc_flux_nca,fno,unet,resnet_iso
  [cahn_hilliard]=bounded_cons_nca,bounded_multiscale_nca,fno
  [heat]=mc_flux_nca,multiscale_flux_nca,pi_nca,resnet_iso,unet
  [adv_diff]=pi_nca,fno,unet,resnet_iso
)
for set in 3e-4:constant 3e-3:constant 1e-3:cosine 3e-3:cosine 3e-4:cosine; do
  lr=${set%%:*}; sch=${set##*:}
  for pde in shallow_water cahn_hilliard heat adv_diff; do
    run --batch 32 --pdes $pde --archs ${S[$pde]} --seeds 2 --lr $lr --schedule $sch --tag sweep_${lr}_${sch}
    run --batch 16 --pdes $pde --archs resnet --seeds 2 --lr $lr --schedule $sch --tag sweep_${lr}_${sch}_b16
  done
done
echo "=== $(date +%T) ALL DONE"
