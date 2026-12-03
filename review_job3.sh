#!/usr/bin/env bash
# Remaining review runs, main protocol (48^2, 1200 steps, K=12, 48 eval; batch 32, full ResNet 16).
# Two streams, one per GPU; each writes its own result files. Usage: bash review_job3.sh A|B
set -u
cd "$(dirname "$0")"
export PYTHONPATH=src XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=${PY:-python}
B="$PY -u -m pinca_jax.bench_all --group special --epochs 1200 --grid 48 --rollout 12 --eval 48"
run() { echo "=== $(date +%T) $*"; $B "$@"; }
CH="--pdes cahn_hilliard"
S1="--seeds 1 --seed-start 1"
C3="--lr 3e-3 --tag sweep_3e-3_constant"
CC="--lr 1e-3 --schedule cosine --tag sweep_1e-3_cosine"
if [ "$1" = A ]; then
# 1. Cahn-Hilliard: clipped + total-restored baselines (same treatment as PI-NCA+B), seeds 0-4
run --batch 16 $CH --archs resnet_cliprest --seeds 5 --tag bounds5_b16
run --batch 32 $CH --archs fno_cliprest --seeds 5 --tag bounds5_fno
# 2. tuned learning rate, five seeds
run --batch 16 $CH --archs resnet --seeds 5 --lr 3e-3 --tag tuned5_b16
run --batch 32 $CH --archs fno --seeds 5 --lr 3e-3 --tag tuned5_fno
# 3. recipe screen (seed 1): cosine on CH ResNet and AD; both settings on heat
run --batch 16 $CH --archs resnet $S1 --lr 1e-3 --schedule cosine --tag sweep_1e-3_cosine_b16
run --batch 32 --pdes adv_diff --archs pi_nca,unet,resnet_iso,fno $S1 $CC
run --batch 32 --pdes heat --archs mc_flux_nca,multiscale_flux_nca,pi_nca,resnet_iso,unet $S1 $C3
run --batch 32 --pdes heat --archs mc_flux_nca,multiscale_flux_nca,pi_nca,resnet_iso,unet $S1 $CC
run --batch 16 --pdes heat --archs resnet $S1 --lr 3e-3 --tag sweep_3e-3_constant_b16
run --batch 16 --pdes heat --archs resnet $S1 --lr 1e-3 --schedule cosine --tag sweep_1e-3_cosine_b16
# 4. more seeds, heat
run --batch 32 --pdes heat --archs mc_flux_nca,multiscale_flux_nca,pi_nca,resnet_iso,unet --seeds 10 --seed-start 10 --tag seeds20
run --batch 16 --pdes heat --archs resnet --seeds 10 --seed-start 10 --tag seeds20_b16
else
run --batch 32 $CH --archs pi_nca_lim,plain_nca_cliprest,resnet_iso_cliprest,unet_iso_cliprest,fno_small_cliprest,ms_pi_nca_lim,unet_cliprest --seeds 5 --tag bounds5
run --batch 32 $CH --archs bounded_cons_nca,bounded_multiscale_nca --seeds 5 --lr 3e-3 --tag tuned5
run --batch 32 --pdes adv_diff --archs unet --seeds 5 --lr 3e-3 --tag tuned5
run --batch 32 --pdes shallow_water --archs pi_nca,mc_flux_nca,unet,resnet_iso,fno $S1 $CC
run --batch 32 $CH --archs bounded_cons_nca,bounded_multiscale_nca,fno $S1 $CC
run --batch 16 --pdes adv_diff --archs resnet $S1 --lr 3e-3 --tag sweep_3e-3_constant_b16
run --batch 16 --pdes adv_diff --archs resnet $S1 --lr 1e-3 --schedule cosine --tag sweep_1e-3_cosine_b16
run --batch 32 --pdes navier_stokes --archs pi_nca,plain_nca,spectral_flux_nca,fno,multiscale_flux_nca $S1 $C3
run --batch 32 --pdes navier_stokes --archs pi_nca,plain_nca,spectral_flux_nca,fno,multiscale_flux_nca $S1 $CC
run --batch 32 $CH --archs bounded_multiscale_nca,bounded_cons_nca --seeds 10 --seed-start 10 --tag seeds20
fi
echo "=== $(date +%T) STREAM $1 DONE"
