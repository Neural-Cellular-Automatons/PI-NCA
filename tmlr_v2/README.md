# TMLR draft v2: review experiments

Everything added for the TMLR revision: the new runs, their results, the statistics, and the rebuilt draft.
`CHANGES.md` lists what ran and what changed; `paper_changes.md` is the readable text diff against the
original draft (`paper_changes.diff` is the raw word diff).

## Layout

| Path | Contents |
|---|---|
| `paper/PI-NCA_TMLR_draft_v2.pdf` | Rebuilt draft (38 pages) |
| `paper/` | LaTeX source (`main_src.tex`), tables, figures, original analysis scripts |
| `results/colab/` | Colab runs: SW/CH controls, AD extra seeds, LR sweep (`all.json`, per-IC errors) |
| `results/kaggle/` | Kaggle runs: clipped baselines + limiter, 3e-3 five-seed check, cosine sweep, heat/CH seeds 10-19 (`job3.json`), NS 3e-3 ten seeds (`ns10.b64`); `all_merged.json` = all new runs; `reviewfacts.json` = statistics |
| `analysis/` | `review_stats.py` (seed-level statistics), `review_tables.py` (LaTeX tables), `review_figures.py` (main-text figures) |
| `../results/stability_cahn_hilliard.json` | Guard-free stress test with the clipped / limited models (local CPU run) |

The run code is in the package itself: `src/pinca_jax/models/review.py` (controls, clipped baselines, flux
limiter), changes to `bench_all.py`, `harness.py` and `models/registry.py` (`--lr`, `--schedule`, `--seed-start`,
`--tag`), tests in `tests/test_review_controls.py`. `review_job*.sh` are the exact job scripts; `review_extract.py`
compacts result files to per-IC errors.

## Protocol

Main matrix protocol: 48² grid, K=12 rollout, 1,200 AdamW steps, batch 32 (full ResNet 16), 48-step evaluation on
eight held-out ICs per seed. Example:

```bash
PYTHONPATH=src python -m pinca_jax.bench_all --group special --epochs 1200 --grid 48 --rollout 12 --eval 48 \
  --batch 32 --pdes cahn_hilliard --archs pi_nca_lim,resnet_cliprest --seeds 5 --tag bounds5
```

## Rebuild statistics, tables, figures and the PDF

The original matrix results are the repository's `results/` folder.

```bash
python tmlr_v2/analysis/review_stats.py results tmlr_v2/results/kaggle/all_merged.json \
  results/stability_cahn_hilliard.json tmlr_v2/results/kaggle/reviewfacts.json
python tmlr_v2/analysis/review_tables.py tmlr_v2/results/kaggle/reviewfacts.json tmlr_v2/paper/analysis/tables
python tmlr_v2/analysis/review_figures.py results tmlr_v2/results/kaggle/all_merged.json \
  tmlr_v2/results/kaggle/reviewfacts.json tmlr_v2/paper/figures
cd tmlr_v2/paper && python analysis/assemble.py && tectonic main.tex
```
