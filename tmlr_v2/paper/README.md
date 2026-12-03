# PI-NCA — TMLR submission draft

- `main.tex` — the paper (single self-contained file, inline bibliography). **This is the file to compile.**
- `figures/*.pdf` — all figures, generated from results.
- `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`, `math_commands.tex` — official TMLR style (github.com/JmlrOrg/tmlr-style-file).
- `main_src.tex` — prose source; `analysis/assemble.py` inlines the generated tables into `main.tex`.
- `analysis/` — `stats.py` (paired tests → `facts.json`), `figures.py`, `tables.py`, `assemble.py`.

Build: `pdflatex main && pdflatex main` (or upload this folder to Overleaf).

Regenerate everything from the raw results:

```
python -I analysis/stats.py ../inputs        # per-IC tables -> facts.json
python -I analysis/seedstats.py ../inputs    # seed-level stats -> seedfacts.json
python analysis/audit.py ../inputs           # reference-solver audit (needs jax) -> audit.json
python -I analysis/flops.py                  # analytic per-cell FLOPs -> flops.json
python -I analysis/figures.py ../inputs
python -I analysis/tables.py ../inputs
python -I analysis/tables_seed.py ../inputs  # seed-level and audit tables (run after tables.py)
python -I analysis/assemble.py
```

`analysis/ns_ref_diverged.npy` flags the 5 of 80 Navier–Stokes evaluation ICs whose reference diverges.
