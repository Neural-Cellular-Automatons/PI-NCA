#!/usr/bin/env bash
# Reduced, prioritised plan for a T4 (~3.5x slower than the original GPU). Same protocol.
set -u
cd "$(dirname "$0")"
export PYTHONPATH=src
PY=${PY:-python}
B="$PY -u -m pinca_jax.bench_all --group special --epochs 1200 --grid 48 --rollout 12 --eval 48"
run() { echo "=== $(date +%T) $*"; $B "$@"; }
# wait for the shallow-water control stage already running from review_job.sh
while pgrep -f "tag review$" >/dev/null; do sleep 30; done

P2=finn,resnet_iso_flux,unet_iso_flux,resid_meanproj,pi_nca_lumped,fno_flux
run --batch 32 --pdes cahn_hilliard --archs $P2 --seeds 5 --tag review5

run --batch 32 --pdes cahn_hilliard --archs pi_nca_lim,ms_pi_nca_lim,plain_nca_clip,plain_nca_cliprest,resnet_iso_clip,resnet_iso_cliprest,unet_iso_clip,unet_iso_cliprest,unet_clip --seeds 5 --tag bounds5
run --batch 16 --pdes cahn_hilliard --archs resnet_clip,resnet_cliprest --seeds 5 --tag bounds5_b16

run --batch 32 --pdes adv_diff --archs pi_nca,fno --seeds 5 --seed-start 5 --tag seeds10

for set in 3e-3:constant 1e-3:cosine; do
  lr=${set%%:*}; sch=${set##*:}
  run --batch 32 --pdes shallow_water --archs pi_nca,mc_flux_nca,unet,resnet_iso,fno --seeds 1 --seed-start 1 --lr $lr --schedule $sch --tag sweep_${lr}_${sch}
  run --batch 32 --pdes cahn_hilliard --archs bounded_cons_nca,bounded_multiscale_nca,fno --seeds 1 --seed-start 1 --lr $lr --schedule $sch --tag sweep_${lr}_${sch}
  run --batch 16 --pdes cahn_hilliard --archs resnet --seeds 1 --seed-start 1 --lr $lr --schedule $sch --tag sweep_${lr}_${sch}_b16
  run --batch 32 --pdes adv_diff --archs pi_nca,unet,resnet_iso,fno --seeds 1 --seed-start 1 --lr $lr --schedule $sch --tag sweep_${lr}_${sch}
done
echo "=== $(date +%T) ALL DONE"
