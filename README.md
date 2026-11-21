# Tabby risk case study

Credit rules to cut PD30 from 4.0% to < 1.8%, find the fraud in country 2, and keep approval rate close to flat.

Result: PD30 4.00% → 1.68% (1.62% on held-out customers), approval 65.2% → 63.6%, fraud-ring merchant blocked.
Full write-up is in the slides (shared separately).

## Setup

Needs [uv](https://docs.astral.sh/uv/). The data is not in the repo.

```bash
uv sync
mkdir -p data/raw
cp "<path>/Case Study - Tabby Risk V4.xlsx" data/raw/
```

The file name must match exactly.

## Run

Run the notebooks in order. Each one reads what the previous one wrote.

1. `notebooks/01_ingest_and_validate.ipynb`: load, 46 data checks, writes `data/processed/sessions_clean.parquet`
2. `notebooks/02_risk_drivers_and_rules.ipynb`: predictors, thresholds, rules R1/R2, fraud (F1)
3. `notebooks/03_swap_in.ipynb`: third-party score, swap-in, policy options, recommendation

VS Code works as is. For Jupyter in the browser: `uv run --with jupyter jupyter lab`

Optional, rebuilds every number used in the slides:

```bash
uv run python scripts/export_deck_numbers.py   # -> reports/deck_numbers.json
```

Outputs are committed, so you can read the notebooks on GitHub without running anything.

## Layout

```
src/processing.py   cleaning, ValidationLog, PD30 and approval rate
src/rules.py        find predictors, threshold curves, rule tree, simulate_policy
src/helpers.py      swap-in grid, policy comparison, formatting
notebooks/          the analysis, 01 → 03
scripts/            deck numbers export
```

## Notes

- PD30 and approval rate are amount-weighted, as in the brief.
- Train/test split is by customer (70/30, seed 42). Same seed everywhere, so re-runs give the same numbers.
- Gender and nationality are analysed but not used in any rule.
