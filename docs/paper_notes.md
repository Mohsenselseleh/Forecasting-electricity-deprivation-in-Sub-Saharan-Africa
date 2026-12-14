# SAFE-Africa: results handover for the paper (14 Dec 2026)

All numbers come from `python scripts/run_all.py` on the WDI snapshot in `data/raw/snapshot.json`.
Each one is traceable to a CSV in `results/`. Figures are in `results/figures/` (PDF, IJCAI-sized) and
LaTeX tables in `results/tables/`. Explore everything with `streamlit run app/app.py`.

## 0. Replication of the draft (sanity check)

Under the draft's protocol (fixed hyperparameters, train 2001–2017), the clean repo reproduces the draft
exactly: AR(1) MAE **1.5570**, Ridge MAE **1.5577** / RMSE **2.5276**, persistence 2.0474, trend 1.7138,
and Ridge validation 1.9862. Tree ensembles differ by 0.01–0.19 (library versions). The data match too:
48 economies, 1,200 rows, 1,184 observed targets, 1,136 supervised rows (800/144/192), and poverty
85.17% missing. → `results/replication.csv`

## 1. Headline findings (proposed contributions)

**C1. Matched benchmark, scored on levels *and* changes.** All 16 models were tuned by expanding-window
CV, refit on ≤ 2020, and scored on the same 192 country-years in 2021–2024 (LSTM included).
Level R² is 0.98–0.99 for *every* model, so it cannot separate them. R² on annual changes ranges from
−0.13 to 0.41. → `tab_main.tex`

| Model | MAE | RMSE | R²(Δ) | MASE |
|---|---|---|---|---|
| Random Forest (Δ) | **1.423** | **2.350** | **0.409** | 0.938 |
| LSTM (Δ) | 1.449 | 2.401 | 0.383 | 0.958 |
| MLP (Δ) | 1.450 | 2.388 | 0.390 | 1.009 |
| Drift (naive) | 1.483 | 2.547 | 0.306 | **0.853** |
| Ridge | 1.487 | 2.442 | 0.362 | 0.928 |
| AR(1) | 1.543 | 2.547 | 0.306 | 1.036 |
| Persistence | 2.047 | 3.057 | 0.000 | 1.111 |
| XGBoost (level) | 2.145 | 3.003 | 0.035 | 1.446 |
| MLP (level) | 2.425 | 3.250 | −0.130 | 1.728 |

**C2. Target parameterisation matters more than model class.** Training on the annual change instead of
the level cuts test MAE by 0.44 (RF), 0.65 (XGBoost), 0.26 (LightGBM), 0.97 (MLP) and 0.62 pp (LSTM).
Level-trained trees cannot extrapolate below the lowest deprivation seen in training, and level-trained
networks must relearn the near-identity map. → `fig1_level_vs_change.pdf`

**C3. Simple dynamics are hard to beat, and the gaps are not significant.** Country-block bootstrap with
Holm correction against the best model: on the 2021–2024 test, **Drift, Ridge, MLP (Δ) and LSTM (Δ) are
statistically indistinguishable from RF (Δ)** (Holm p ≥ 0.78). All level-trained flexible models are
significantly worse (p ≤ 0.002). The 720-row rolling backtest (2010–2024) gives the same picture with
MLP (Δ) on top: AR(1), Ridge, Ridge (Δ), RF (Δ), LSTM (Δ) and Drift are all within Holm p > 0.5 of it.
→ `significance.csv`

**C4. AR(1) vs Ridge (the draft's open question).** On MAE the difference is not significant in either
sample. Test: Ridge better by 0.056, 95% CI [−0.026, 0.140], p = 0.19. Backtest: AR(1) better by 0.010,
CI [−0.081, 0.060], p = 0.79. On squared error Ridge is better in the 2021–2024 test (p = 0.026) but
not in the backtest (p = 0.72). So the RMSE advantage is not robust across periods. → `tab_ar1_ridge.tex`

**C5. Ablation: covariates carry nonlinear signal about *change*.** Covariates-only models are useless
for levels (MAE 8–11) but, given the change target, match or beat the full model: RF (Δ) 1.412,
XGBoost (Δ) 1.460. Lag-only change models are worse: RF (Δ) 1.698, XGBoost (Δ) 1.593. Tuned Ridge (Δ)
shrinks every covariate to ~0 (α = 10⁵, top of grid): the signal is not linear. → `tab_ablation.tex`

**C6. Calibrated intervals with backtested coverage (the uncertainty-aware contribution).** At a nominal
90%, conformal intervals reach 90–93% empirical coverage on 2021–2024 for the competitive models:
split 92–96%, rolling 92–93%, ACI 87.5–90.6%. On the interval score (lower is better), split and ACI
intervals around Ridge, XGBoost (Δ) and LSTM (Δ) score best (12.7–13.5). Persistence intervals
under-cover with adaptive methods (85%).
For **multi-step recursive** forecasts (h = 1..6, Ridge (Δ)), horizon-wise conformal holds coverage near
nominal at every horizon. Absolute scores give 93–95% coverage with mean width 10.7 pp (h = 1) to 24.5 pp
(h = 6). Volatility-normalised scores give 88.5–92% with mean width 12.2 to 33.0 pp. Normalisation is not
more efficient on average: it moves width from stable, near-universal-access countries (narrow bands) to
volatile ones (wide bands). Projections use the normalised variant because a ±12 pp band is meaningless
for a country at 2% deprivation; report both.
Coverage is marginal: per-country coverage varies (see the app, *Uncertainty* → *Country-level coverage*).
→ `fig2_calibration.pdf`, `tab_conformal.tex`

**C7. People, not just percentages.** The draft's 33.2% "2030 mean" is an *unweighted* country average.
Population-weighted deprivation is 44.9% in 2024 and is projected at 37.2% in 2030 (Ridge (Δ), the best
model averaged over horizons 1–6 in the recursive backtest). The number of people without electricity
barely moves: **579 M (2024) → 557 M (2030)**. The conservative 90% envelope is 380–762 M, because
population growth (~2.5%/yr) offsets most access gains. That is consistent with Tracking SDG7 2026
(563 M in SSA in 2024, 86% of the global deficit). The largest projected deficits by people are
DR Congo (92 M), Nigeria, Ethiopia and Tanzania. The highest rates are South Sudan (86%), Chad (78%),
Malawi (76%), CAR (74%), Burundi (72%) and Niger (71%). → `fig3_outlook_2030.pdf`

**C8. Equity audit.** With official World Bank income groups (replacing the median-GDP split), MAE in
low-income countries minus all others is +0.01 pp, 95% country-block CI [−0.60, 0.62]: no detectable gap.
The harder stratum is the **mid tier (20–60% deprived)**: MAE 1.65 with **bias +0.47**, meaning progress is
*under*-predicted. The largest country errors are Zimbabwe, Rwanda, Senegal, Benin and Burkina Faso.
Rwanda (+3.9), Senegal (+3.3) and Benin (+2.9) all electrified faster than any model expected. Fast,
policy-driven electrification is exactly what history-based forecasters miss, which is a useful message
for the African setting.

**C9. Generalisation to unseen countries** (6-fold leave-countries-out): Ridge (Δ) 1.84, AR(1) 1.85,
Ridge 1.88, Drift 1.89, XGBoost (Δ) 1.93, persistence 2.16, XGBoost (level) 2.82. This is directly
comparable in spirit to File (2026), who reports LOCO MAE 1.93 for linear regression on 45 countries.

## 2. Positioning against File (2026), from verified facts

File (2026) covers 45 countries (2001–2023) with LR/RF/XGBoost/LightGBM plus persistence, leave-one-country-out
validation, and Ethiopia scenarios, with **90% residual-propagation intervals for Ethiopia only, coverage never
backtested**. SAFE-Africa adds: (i) 48 countries to 2024; (ii) statistical and neural baselines (drift, AR(1),
MLP, LSTM) on matched rows; (iii) change-based scoring and the level-vs-change finding; (iv) paired
country-block significance tests; (v) conformal intervals for all countries, with coverage backtested at
horizons 1–6; (vi) population-weighted and people-count projections; and (vii) an income-group equity audit.
**Do not claim to be first to quantify uncertainty.** Claim calibrated, backtested, all-country intervals.
Also acknowledge IBM/UNDP (1 km forecasts to 2030, no published metrics) and Hasan et al. (2025).

## 3. Draft abstract (≈190 words; for 20 Dec)

> Forecasts of national electricity access guide SDG 7 planning, yet published benchmarks compare models on
> level accuracy, which rewards persistence, and rarely quantify uncertainty. We present SAFE-Africa, a
> reproducible, uncertainty-aware benchmark for forecasting annual electricity deprivation in 48 Sub-Saharan
> African economies (2000–2024) from public World Development Indicators. Sixteen forecasters, from naive
> drift to LSTMs, are tuned by expanding-window cross-validation and compared on matched test rows, on both
> levels and annual changes, with country-block bootstrap tests. Every model attains R² ≥ 0.98 on levels,
> but R² on annual changes ranges from −0.13 to 0.41. Learning annual changes rather than levels reduces error by
> 0.26–0.97 percentage points for tree ensembles and neural networks. After this change the best learners are
> statistically indistinguishable from a country-drift random walk. Split, rolling and adaptive conformal
> prediction intervals achieve 90–93% empirical coverage at a 90% target, and horizon-wise calibration holds
> coverage near nominal up to six years ahead. Under status-quo assumptions, the population-weighted
> deprivation rate falls from 44.9% (2024) to 37.2% (2030), but population growth keeps about 557 million
> people without electricity. Forecasts under-predict rapid electrification in mid-access countries such
> as Rwanda and Senegal.

## 4. Suggested 7-page layout

1. Introduction (0.75 p): SDG 7 gap (Tracking SDG7 2026), why levels mislead, contributions C1–C7
2. Related work (0.75 p): remote sensing (Min 2013, Falchetta 2019, Dhorne 2021), mobile data (State 2023), File 2026, IBM/UNDP, conformal for time series (Gibbs & Candès 2021; Barber et al. 2023)
3. Data and protocol (1 p): panel, leakage-free lags, splits, tuning, metrics including MASE and R²(Δ), bootstrap
4. Results (2 p): Table main, Fig 1, significance, ablation
5. Uncertainty (1 p): Fig 2, conformal table, country-level caveat
6. 2030 outlook and equity (0.75 p): Fig 3, mid-tier bias, Rwanda/Senegal
7. Ethics and limitations (0.5 p, **required by the call**): modelled WDI target; national scale; access ≠ reliability/affordability; frozen covariates; marginal coverage; misuse risk (deprioritising countries); data sovereignty and the value of national statistics offices

## 5. Open items / honest caveats for the paper

- The rolling backtest's MAE (~1.9) is higher than the 2021–2024 test (~1.45): earlier years were more volatile. Report both.
- Ridge (Δ) α sits at the top of the grid. Say so; it is equivalent to persistence + pooled mean change plus negligible covariate terms.
- The best model differs between test (RF Δ) and backtest (MLP Δ). This supports C3: no single winner.
- People-count envelope sums country bounds (conservative, not a joint interval); population is extrapolated, not from UN WPP.
- Exchangeability is violated; report coverage as empirical, not guaranteed.
