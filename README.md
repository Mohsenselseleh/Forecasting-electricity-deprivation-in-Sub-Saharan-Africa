# SAFE-Africa: an uncertainty-aware benchmark for forecasting electricity deprivation in Sub-Saharan Africa

Forecasting annual national **electricity deprivation** (% of people without access, `100 − EG.ELC.ACCS.ZS`)
for the 48 economies of the World Bank Sub-Saharan Africa region, 2000–2024, using publicly available
World Development Indicators.

The repository runs the whole study from one command: data download, 16 forecasters from naive baselines
to LSTMs, matched evaluation on levels and on annual changes, significance tests, ablations, conformal
prediction intervals with backtested coverage, and 2030 projections in percentages and in people. An
interactive app lets you explore every result.

> Prepared for the Deep Learning Indaba 2027 call for papers (IJCAI special volume).
> Abstract 20 Dec 2026, full paper 28 Dec 2026 (AoE).

## Quick start

```bash
python -m venv venv
pip install -r requirements.txt
python scripts/run_all.py            # ~30-40 min on a laptop CPU; --fast for a ~5 min smoke run
python scripts/make_paper_assets.py  # paper figures (PDF/PNG) + LaTeX tables
streamlit run app/app.py             # interactive results explorer
python -m pytest -q tests            # unit tests for the statistical machinery
```

The first run downloads WDI from the public World Bank API and caches it in `data/raw/` with a retrieval
timestamp (`snapshot.json`). Use `--refresh` to re-download. Later runs are offline and deterministic (seeded).

## What the study does

| # | Experiment | Output in `results/` |
|---|---|---|
| 1 | Expanding-window CV tuning (cutoffs 2009/12/15/17, 3-year folds) for every learner, including the LSTM's training length (it overfits ~800 sequences without it) | `cv_best.csv`, `tuned_params.json` |
| 2 | **Replication** of the draft manuscript protocol (fixed hyperparameters, train ≤ 2017) | `replication.csv` |
| 3 | **Main benchmark**: tuned models refit on ≤ 2020, one-step test 2021–2024 on 192 *matched* rows (LSTM included) | `main_results.csv`, `preds_test.csv` |
| 4 | Rolling-origin backtest: refit every year, one-step forecasts 2010–2024 (720 rows) | `backtest_results.csv`, `backtest_by_year.csv` |
| 5 | **Significance**: AR(1) vs Ridge and every model vs the best. Paired country-block bootstrap, cluster-robust DM-type t, Wilcoxon; Holm-adjusted | `significance.csv` |
| 6 | **Ablation**: full vs lag-only vs covariates-only, crossed with level vs change target | `ablation.csv` |
| 7 | **Conformal intervals** (80/90/95%): split, volatility-normalised, Mondrian by deprivation tier, rolling, adaptive (ACI) | `conformal_summary.csv`, `conformal_by_*.csv`, `aci_trace.csv` |
| 8 | Multi-horizon recursive backtest (h = 1..6) with horizon-wise conformal calibration | `horizon_mae.csv`, `horizon_conformal.csv` |
| 9 | 2025–2030 projections with intervals, population-weighted rates and **people without electricity** | `projections.csv`, `projection_aggregates.csv` |
| 10 | Explainability: exact TreeSHAP (XGBoost), standardised Ridge coefficients | `explainability.csv`, `shap_xgb_test.csv` |
| 11 | Equity audit by World Bank income group, deprivation tier and country, with a bootstrap gap test | `equity.csv` |
| 12 | Leave-countries-out generalisation (GroupKFold, 6 folds) | `holdout_results.csv` |

**Scoring on annual changes.** Every model is scored on levels (MAE, RMSE, R², bias) and on the implied
annual change: MAE(Δ); R²(Δ) relative to the zero-change forecast; MASE scaled by each country's in-sample
mean |Δ|; and directional accuracy. High level-R² mostly reflects stable cross-country differences.

**"(Δ)" models** learn `D(t) − D(t−1)` and add it back to last year's value. This is the single largest
lever for trees and neural networks, which cannot extrapolate beyond the levels seen in training.

**Conformal intervals on panel data.** Exchangeability fails here: years are serially dependent and countries
are clusters. So the coverage theorem is not assumed. We report empirical coverage overall and by year,
tier, income group and country, and use rolling and adaptive variants built for drift.

## Repository layout

```
safe_africa/          the package
  config.py           every experimental constant (indicators, splits, alphas, seeds)
  data.py             World Bank API download + cached snapshot + balanced panel
  features.py         leakage-free t-1 lags, trend/drift/volatility helpers, LSTM windows
  models.py           16 forecasters behind one fit/predict interface
  metrics.py          level + change metrics, country-block bootstrap, Holm
  conformal.py        split / normalised / Mondrian / rolling / ACI intervals, interval score
  experiments.py      the 12 experiments above
scripts/run_all.py    reproduce everything
scripts/make_paper_assets.py   figures + LaTeX tables for the IJCAI paper
app/app.py            Streamlit explorer (reads results/ only)
tests/                unit tests (conformal quantile, coverage, bootstrap size, no look-ahead)
docs/                 literature verification, paper notes, submission checklist
```

## Data

World Bank World Development Indicators (15 series, see `safe_africa/config.py`). The poverty headcount
is excluded by the 70% training-missingness rule (85% missing). Ridge, RF, MLP and LSTM use training-median
imputation and standardisation. XGBoost and LightGBM handle missing values natively.

## Limitations and ethics (short form; see the paper)

- WDI access rates are partly modelled between surveys, which favours smooth (persistence/trend) forecasters.
- National averages hide sub-national and rural–urban gaps; the target measures a connection, not reliable or affordable service.
- Projections freeze covariates at 2024 values; they describe momentum, not the effect of policy.
- Conformal coverage is marginal, not per-country; a few countries are missed repeatedly (shown in the app).
- Forecasts should support, not replace, local evidence; a favourable projection must not be used to deprioritise a country.

## Citation

Anonymised for double-blind review. Code licence and citation will be added at camera-ready.
