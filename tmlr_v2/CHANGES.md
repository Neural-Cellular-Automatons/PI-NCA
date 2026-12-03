# TMLR draft v2: what was run, what changed

Draft: `paper/PI-NCA_TMLR_draft_v2.pdf` (38 pages; v1 was 32). Source diff: `paper_changes.diff`, readable version
`paper_changes.md` (word-level diff of `main_src.tex` and the claims table against the original TMLR draft source;
the original is kept unchanged outside this repo).

## Runs (same protocol as the main matrix: 48², K=12, 1,200 AdamW steps, batch 32 / 16 for full ResNet, same seeds and held-out ICs)

Hardware: Colab T4 and Kaggle 2x T4 (the main matrix used another GPU). Check: SW PI-NCA seeds 0-1 re-trained =
0.007995 / 0.004680 vs paper 0.007995 / 0.004677. Raw per-IC results: `tmlr_v2/results/colab/all.json` (Colab),
`tmlr_v2/results/kaggle/job3.json` + `ns10.b64` (Kaggle), all merged in `tmlr_v2/results/kaggle/all_merged.json`;
statistics: `tmlr_v2/results/kaggle/reviewfacts.json` (from `tmlr_v2/analysis/review_stats.py`).

| Point | What ran | Result |
|---|---|---|
| (2) SW, 5 seeds | FINN-style, flux head on FNO / ResNet-S / U-Net-S, per-field mean-projected residual, lumped | PI-NCA beats FINN-style 1.20x (5/5 seeds). Flux head helps all three backbones ~1.4x (5/5); FNO+flux 0.0063 is the best SW model. Projection 3.1x worse than PI-NCA; per-field vs lumped projection: no difference. |
| (2) CH, 5 seeds | same controls | FINN-style 1.8x better than PI-NCA (5/5) and lower mean than bounded flux models (not resolved). Flux head hurts FNO (0.92x), neutral on ResNet-S / U-Net-S. |
| (3) CH guard-free (local CPU, 16², as paper) | 17 added models: every unconstrained baseline clipped (+/- restore), PI-NCA+B, PI-NCA / MS-PI-NCA + local flux limiter | Original 10 rows reproduced exactly; all 17 added models survive 96/96. Survival comes from the bound, not the flux form. |
| (3) CH accuracy, 5 seeds (Kaggle) | every unconstrained baseline with clip + restore; PI-NCA / MS-PI-NCA + limiter | Clip helps NCA/CNNs 1.3-1.5x (5/5), not the FNOs. Clipped ResNet 0.339 beats PI-NCA+B (0.377) and MS-PI-NCA+B (0.359) on 5/5; clipped U-Net 0.345 level. Limiter models 0.259 / 0.253: best CH models, 1.3x ahead of clipped ResNet/U-Net (5/5), lower mean than FINN-style (not resolved). |
| (4) more seeds | AD PI-NCA vs FNO, seeds 5-9; heat (5 models) and CH (bounded pair), seeds 10-19 | AD 10 seeds unresolved. Heat 20 seeds: MS-PI-NCA beats U-Net 1.16x [1.02,1.32], 14/20, p=0.029; other heat pairs unresolved. CH 20 seeds: MS-PI-NCA+B vs PI-NCA+B 1.01, unresolved. |
| (4) recipe sweep, seed 1 | lr 3e-3 and cosine decay for every model in the claims table, all five PDEs | Only ordering that flips at best setting: NCA vs identity on NS. Cosine helps no CH model. |
| (4) recipe check, 5 / 10 seeds | CH: PI-NCA+B, MS-PI-NCA+B, ResNet, FNO at 3e-3; AD: U-Net at 3e-3; NS: NCA and PI-NCA at 3e-3 (10 seeds) | CH margin over ResNet holds at each model's better setting (1.37x / 1.32x, 5/5); ResNet at 3e-3 fails on one seed (error 2.0). AD U-Net gain not consistent; PI-NCA still 2.19x better. NS: NCA beats identity on 8/10 seeds by a median 7% but its error exceeds 1 on two, so still not consistently better (0.58 [0.33,1.09]); PI-NCA unchanged. No claims-table ordering changes. |

## Paper edits

- Removed the "What would change our conclusions" paragraph and every "not done / not tested" sentence added earlier.
- Abstract (iv), (v) and last sentence; contributions 3-4; summary of findings.
- Experiment-groups table: rows for main-protocol controls (incl. clipped baselines), extra seeds, recipe sweep (incl. cosine), recipe check.
- SW / CH / heat / AD result paragraphs updated; claims-table AD-vs-FNO row now ten seeds (dagger in caption).
- New main-text Figure "Where the Cahn-Hilliard accuracy comes from" (`figures/fig_bounds.pdf`).
- Bound handling: local flux limiter results with seed-level intervals.
- Section 5.6: Table 6 (controls under the main protocol); head-transfer, FINN and per-field paragraphs rewritten to the new results.
- Section 5.7: clipped / limited models in the guard-free test (+ appendix table).
- Section "Sensitivity to the training recipe": both recipe changes on all five PDEs, new main-text Figure (`figures/fig_recipe.pdf`), and the five/ten-seed check.
- New appendix tables: recipe sweep (3 settings), recipe check at more seeds, twenty seeds, clipped baselines in the accuracy setting.
- Practitioner guide, limitations (ii), (iii), conclusion: aligned with the results.

## Substantive shifts (honest, from the new runs)

1. "FINN-style is stronger at matched size" now holds on Cahn-Hilliard only; on shallow water PI-NCA wins.
2. On Cahn-Hilliard, given the same clip + restore, the ResNet and U-Net are as accurate as the bounded flux models; with the local limiter, flux models are the most accurate models trained there.
3. The accuracy benefit comes from the divergence update, not from per-field conservation by itself.
4. Heat at twenty seeds: MS-PI-NCA has a small resolved edge over the U-Net.
5. No claims-table ordering changes under the recipe checks.
