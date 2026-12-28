"""Central configuration for the SAFE-Africa benchmark.

Every number that defines an experiment lives here, so the paper and the code
cannot drift apart. Change a value here and rerun `python scripts/run_all.py`.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

SEED = 2027

# ---------------------------------------------------------------- data
REGION = "SSF"  # World Bank: Sub-Saharan Africa (all income levels)
YEAR_START, YEAR_END = 2000, 2024

TARGET_SOURCE = "EG.ELC.ACCS.ZS"  # access to electricity (% of population)
TARGET = "deprivation"            # 100 - access

# 14 predictors + poverty (dropped by the missingness rule), as in the manuscript.
INDICATORS: dict[str, str] = {
    "EG.ELC.ACCS.ZS": "access",
    "NY.GDP.PCAP.KD": "gdp_pc",            # constant 2015 US$
    "SL.UEM.TOTL.ZS": "unemployment",      # modelled ILO estimate
    "IT.NET.USER.ZS": "internet",
    "SP.RUR.TOTL.ZS": "rural_share",
    "SP.POP.TOTL": "population",
    "FP.CPI.TOTL.ZG": "inflation",
    "EG.FEC.RNEW.ZS": "renewable_share",
    "SP.DYN.LE00.IN": "life_expectancy",
    "SH.DYN.MORT": "child_mortality",      # under-5, per 1,000 live births
    "SH.H2O.BASW.ZS": "water",             # basic drinking water services
    "SH.STA.BASS.ZS": "sanitation",        # basic sanitation services
    "IT.CEL.SETS.P2": "mobile",
    "SP.POP.GROW": "pop_growth",
    "SI.POV.DDAY": "poverty",              # $2.15/day headcount
}
MISSINGNESS_THRESHOLD = 0.70  # drop predictor if >70% missing in training rows

# ---------------------------------------------------------------- splits (target years)
TRAIN_YEARS = (2001, 2017)
VAL_YEARS = (2018, 2020)
TEST_YEARS = (2021, 2024)
CV_CUTOFFS = (2009, 2012, 2015, 2017)  # expanding-window folds (train <= cutoff, next 3 years validate)
CV_HORIZON = 3

# ---------------------------------------------------------------- models
LSTM_WINDOW = 3
TREND_WINDOW = 5

# ---------------------------------------------------------------- uncertainty
ALPHAS = (0.20, 0.10, 0.05)   # nominal coverage 80 / 90 / 95 %
ACI_GAMMA = 0.01              # adaptive conformal step size (Gibbs & Candes 2021)
TIERS = {                     # Mondrian strata on lagged deprivation (%), right-closed bins
    "low (<=20%)": (-1, 20),
    "mid (20-60%)": (20, 60),
    "high (>60%)": (60, 101),
}
MAX_HORIZON = 6               # 2025..2030
PROJECTION_YEARS = tuple(range(2025, 2031))

# ---------------------------------------------------------------- inference
N_BOOT = 5000


def ensure_dirs() -> None:
    for p in (DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
