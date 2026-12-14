"""Point-forecast metrics on levels and on annual changes, plus paired inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

LAG = f"lag_{C.TARGET}"


def level_metrics(y, p) -> dict:
    e = np.asarray(y) - np.asarray(p)
    ss_tot = ((y - np.mean(y)) ** 2).sum()
    return {
        "MAE": np.abs(e).mean(),
        "RMSE": np.sqrt((e**2).mean()),
        "R2": 1 - (e**2).sum() / ss_tot,
        "Bias": -e.mean(),  # mean(pred - actual): >0 means over-predicting deprivation
    }


def change_metrics(y, p, lag, scale) -> dict:
    """Score the implied annual change. Persistence predicts zero change.

    MASE scales each error by the country's in-sample mean |annual change|
    (Hyndman & Koehler 2006), so countries with fast-moving access count as much
    as near-universal ones.
    """
    dy, dp = np.asarray(y) - lag, np.asarray(p) - lag
    e = dy - dp
    return {
        "MAE_change": np.abs(e).mean(),
        "R2_change": 1 - (e**2).sum() / (dy**2).sum(),  # vs the zero-change (persistence) benchmark
        "DirAcc": np.mean(np.sign(dp) == np.sign(dy)),
        "MASE": np.mean(np.abs(e) / scale),
    }


def scale_by_country(sup: pd.DataFrame, upto_year: int) -> pd.Series:
    """In-sample naive (persistence) MAE per country using years <= upto_year."""
    s = sup[sup["year"] <= upto_year].groupby("iso3")["delta"].apply(lambda d: d.abs().mean())
    return s.clip(lower=0.1)


def score_table(df: pd.DataFrame, pred_cols: list[str], scale: pd.Series) -> pd.DataFrame:
    rows = []
    sc = df["iso3"].map(scale).fillna(scale.median()).to_numpy()
    for c in pred_cols:
        r = {"model": c, "n": len(df)}
        r |= level_metrics(df[C.TARGET].to_numpy(), df[c].to_numpy())
        r |= change_metrics(df[C.TARGET].to_numpy(), df[c].to_numpy(), df[LAG].to_numpy(), sc)
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ paired inference
def paired_country_bootstrap(df, a, b, loss="abs", n_boot=C.N_BOOT, seed=C.SEED) -> dict:
    """Difference in mean loss (a - b) with countries resampled as blocks.

    Errors are correlated within a country across years, so resampling rows
    would overstate precision. Negative diff means model a is more accurate.
    """
    f = np.abs if loss == "abs" else np.square
    d = f(df[C.TARGET] - df[a]) - f(df[C.TARGET] - df[b])
    by = pd.DataFrame({"iso3": df["iso3"].to_numpy(), "d": d.to_numpy()}).groupby("iso3")["d"]
    sums, counts = by.sum().to_numpy(), by.count().to_numpy()
    rng = np.random.default_rng(seed)
    k = len(sums)
    draws = rng.integers(0, k, size=(n_boot, k))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    obs = sums.sum() / counts.sum()
    # two-sided p-value from the centred bootstrap distribution
    p = np.mean(np.abs(boot - obs) >= abs(obs))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Wilcoxon signed-rank on country-mean differentials (48 independent-ish units)
    cm = sums / counts
    w = stats.wilcoxon(cm) if np.any(cm != 0) else None
    # cluster-robust t (Diebold-Mariano style with country clusters)
    se = np.sqrt(k / (k - 1) * np.sum((sums - obs * counts) ** 2)) / counts.sum()
    t = obs / se if se > 0 else np.nan
    return {
        "a": a, "b": b, "loss": loss, "diff": obs, "ci_lo": lo, "ci_hi": hi, "p_boot": p,
        "p_wilcoxon": w.pvalue if w else np.nan,
        "t_cluster": t, "p_cluster": 2 * stats.t.sf(abs(t), df=k - 1) if np.isfinite(t) else np.nan,
        "countries_a_better": int((cm < 0).sum()), "countries": k,
    }


def holm(pvals: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values."""
    order = pvals.sort_values().index
    m = len(pvals)
    adj, running = {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[idx]))
        adj[idx] = running
    return pd.Series(adj)[pvals.index]
