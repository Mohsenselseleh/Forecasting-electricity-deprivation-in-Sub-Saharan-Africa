"""Turn the panel into a supervised one-step-ahead forecasting table.

Row (i, t) holds the target D(i, t) and predictors observed in year t-1 only,
so no information from the forecast year leaks into the inputs. Lags are built
within each country and require consecutive years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ID = ["iso3", "country", "income_group", "year"]


def predictor_names(panel: pd.DataFrame) -> list[str]:
    """Raw variables used as lagged predictors, after the missingness rule.

    The rule is applied on training years only, so the test set cannot
    influence which variables enter the model.
    """
    train = panel[panel["year"].between(C.TRAIN_YEARS[0] - 1, C.TRAIN_YEARS[1] - 1)]
    cands = [v for v in C.INDICATORS.values() if v not in ("access",)]
    keep = [C.TARGET] + [
        v for v in cands if v != C.TARGET and train[v].isna().mean() <= C.MISSINGNESS_THRESHOLD
    ]
    return keep


def _trend_pred(hist: np.ndarray, years: np.ndarray, t: int) -> float:
    """Country-specific OLS line through up to TREND_WINDOW prior observations."""
    m = ~np.isnan(hist)
    hist, years = hist[m][-C.TREND_WINDOW:], years[m][-C.TREND_WINDOW:]
    if len(hist) < 2:
        return hist[-1] if len(hist) else np.nan
    b, a = np.polyfit(years, hist, 1)
    return a + b * t


def make_supervised(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    variables = predictor_names(panel)
    feats = [f"lag_{v}" for v in variables]
    out = []
    for iso, g in panel.groupby("iso3", sort=True):
        g = g.sort_values("year").reset_index(drop=True)
        lagged = g[variables].shift(1)
        lagged.columns = feats
        consecutive = g["year"].diff().eq(1)
        dep = g[C.TARGET].to_numpy()
        yrs = g["year"].to_numpy()
        trend = [np.nan] + [_trend_pred(dep[:k], yrs[:k], yrs[k]) for k in range(1, len(g))]
        # mean of the last <=5 observed annual changes (random walk with drift)
        d = pd.Series(dep).diff()
        drift = d.shift(1).rolling(C.TREND_WINDOW, min_periods=1).mean().fillna(0.0)
        # country volatility: mean |change| over the previous <=5 years (for normalised conformal)
        vol = d.abs().shift(1).rolling(C.TREND_WINDOW, min_periods=1).mean()
        frame = pd.concat([g[ID + [C.TARGET, "population"]], lagged], axis=1)
        frame["trend_pred"] = trend
        frame["drift"] = drift.to_numpy()
        frame["vol"] = vol.to_numpy()
        frame = frame[consecutive.to_numpy()]
        out.append(frame)
    sup = pd.concat(out, ignore_index=True)
    sup = sup.dropna(subset=[C.TARGET, f"lag_{C.TARGET}"]).reset_index(drop=True)
    sup["delta"] = sup[C.TARGET] - sup[f"lag_{C.TARGET}"]
    sup["split"] = np.select(
        [
            sup["year"].between(*C.TRAIN_YEARS),
            sup["year"].between(*C.VAL_YEARS),
            sup["year"].between(*C.TEST_YEARS),
        ],
        ["train", "val", "test"],
        default="none",
    )
    # volatility floor so near-universal-access countries do not get zero-width intervals
    sup["vol"] = sup["vol"].fillna(sup["vol"].median()).clip(lower=0.25)
    sup["tier"] = pd.cut(
        sup[f"lag_{C.TARGET}"],
        bins=[-1, 20, 60, 101],
        labels=list(C.TIERS.keys()),
    ).astype(str)
    return sup, feats


def add_sequences(sup: pd.DataFrame, feats: list[str], window: int = C.LSTM_WINDOW) -> np.ndarray:
    """Index array (n, window) pointing at the rows that form each row's LSTM sequence.

    Sequence for target year t uses lagged features from target years t-window+1..t,
    i.e. raw observations from years t-window..t-1. -1 marks rows without a full window.
    """
    idx = np.full((len(sup), window), -1, dtype=int)
    key = {(r.iso3, r.year): i for i, r in enumerate(sup[["iso3", "year"]].itertuples(index=False))}
    for i, (iso, yr) in enumerate(zip(sup["iso3"], sup["year"])):
        rows = [key.get((iso, yr - k)) for k in range(window - 1, -1, -1)]
        if all(r is not None for r in rows):
            idx[i] = rows
    return idx
