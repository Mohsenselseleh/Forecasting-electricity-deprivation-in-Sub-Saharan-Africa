"""Distribution-free prediction intervals for panel forecasts.

Implemented variants (all symmetric around the point forecast, clipped to [0, 100]):

* split        - one calibration period, finite-sample corrected quantile of |residual|
                 (Vovk et al. 2005; Lei et al. 2018).
* normalised   - scores |r| / sigma_i where sigma_i is the country's recent mean
                 |annual change|, so stable countries get narrow bands and fast movers wide ones.
* mondrian     - separate quantiles per deprivation tier (class-conditional conformal).
* rolling      - recalibrate every forecast year on all earlier out-of-sample residuals.
* aci          - adaptive conformal inference (Gibbs & Candes 2021): the working alpha is
                 updated each year from realised miscoverage, which targets long-run coverage
                 without exchangeability.

Panel data break exchangeability (serial dependence, country clusters), so the
finite-sample guarantee does not formally hold; we therefore report empirical
coverage by year, tier and country rather than relying on the theorem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def cq(scores: np.ndarray, alpha: float) -> float:
    """Conformal quantile: the ceil((n+1)(1-alpha))/n empirical quantile."""
    s = np.sort(np.asarray(scores)[~np.isnan(scores)])
    n = len(s)
    if n == 0:
        return np.nan
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def interval(pred, half):
    return np.clip(pred - half, 0, 100), np.clip(pred + half, 0, 100)


def interval_score(y, lo, hi, alpha):
    """Winkler / Gneiting-Raftery interval score (lower is better)."""
    return (hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)


def evaluate(y, lo, hi, alpha) -> dict:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return {
        "coverage": np.mean((y >= lo) & (y <= hi)),
        "width": np.mean(hi - lo),
        "interval_score": np.mean(interval_score(y, lo, hi, alpha)),
    }


# ------------------------------------------------------------------ methods
def split(cal: pd.DataFrame, test: pd.DataFrame, pred: str, alpha: float, normalised=False):
    r = (cal[C.TARGET] - cal[pred]).abs()
    if normalised:
        q = cq((r / cal["vol"]).to_numpy(), alpha)
        half = q * test["vol"].to_numpy()
    else:
        half = np.full(len(test), cq(r.to_numpy(), alpha))
    return interval(test[pred].to_numpy(), half)


def mondrian(cal, test, pred, alpha, normalised=True):
    half = np.full(len(test), np.nan)
    for tier in test["tier"].unique():
        c, m = cal[cal["tier"] == tier], (test["tier"] == tier).to_numpy()
        r = (c[C.TARGET] - c[pred]).abs()
        if normalised:
            half[m] = cq((r / c["vol"]).to_numpy(), alpha) * test.loc[m, "vol"].to_numpy()
        else:
            half[m] = cq(r.to_numpy(), alpha)
    return interval(test[pred].to_numpy(), half)


def rolling(history: pd.DataFrame, test: pd.DataFrame, pred: str, alpha: float, normalised=True, window=None):
    """For test year t calibrate on out-of-sample residuals from years < t (optionally last `window` years)."""
    lo = np.full(len(test), np.nan)
    hi = lo.copy()
    pool = pd.concat([history, test])
    for t in sorted(test["year"].unique()):
        c = pool[pool["year"] < t]
        if window:
            c = c[c["year"] >= t - window]
        m = (test["year"] == t).to_numpy()
        lo[m], hi[m] = split(c, test[m], pred, alpha, normalised)
    return lo, hi


def aci(history: pd.DataFrame, test: pd.DataFrame, pred: str, alpha: float, gamma=C.ACI_GAMMA, normalised=True):
    """Adaptive conformal inference, updated once per forecast year across all countries.

    Starts the online update at the first year of `history` so the working alpha
    has adapted before the test period begins.
    """
    pool = pd.concat([history, test]).sort_values("year")
    years = sorted(pool["year"].unique())
    a_t = alpha
    lo = np.full(len(test), np.nan)
    hi = lo.copy()
    trace = []
    for t in years[1:]:
        c = pool[pool["year"] < t]
        cur = pool[pool["year"] == t]
        r = (c[C.TARGET] - c[pred]).abs()
        s = (r / c["vol"]) if normalised else r
        q = cq(s.to_numpy(), float(np.clip(a_t, 1e-3, 0.999)))
        half = q * (cur["vol"].to_numpy() if normalised else 1.0)
        l, h = interval(cur[pred].to_numpy(), half)
        err = np.mean((cur[C.TARGET].to_numpy() < l) | (cur[C.TARGET].to_numpy() > h))
        trace.append({"year": t, "alpha_t": a_t, "miscoverage": err})
        a_t = a_t + gamma * (alpha - err) * len(cur)  # batch update: one step per country
        m = (test["year"] == t).to_numpy()
        if m.any():
            idx = cur.index.get_indexer(test.index[m])
            lo[m], hi[m] = l[idx], h[idx]
    return lo, hi, pd.DataFrame(trace)
