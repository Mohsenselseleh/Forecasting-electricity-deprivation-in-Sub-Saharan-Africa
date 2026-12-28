"""Fast checks of the pieces that the paper's claims rest on."""
import numpy as np
import pandas as pd
import pytest

from safe_africa import conformal as CP
from safe_africa import metrics as M


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 20)  # n = 19
    assert CP.cq(s, 0.10) == 18  # ceil(20 * 0.9) = 18th smallest
    assert CP.cq(s, 0.01) == np.inf  # not enough calibration points


def test_split_conformal_coverage_iid():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(200):
        n = 200
        y = rng.normal(size=2 * n)
        df = pd.DataFrame({"deprivation": y + 50, "p": 50.0, "vol": 1.0})
        lo, hi = CP.split(df.iloc[:n], df.iloc[n:], "p", 0.1)
        covs.append(np.mean((df["deprivation"].iloc[n:] >= lo) & (df["deprivation"].iloc[n:] <= hi)))
    assert 0.88 <= np.mean(covs) <= 0.93


def test_interval_score_penalises_misses():
    assert CP.interval_score(5.0, 4.0, 6.0, 0.1) == pytest.approx(2.0)
    assert CP.interval_score(7.0, 4.0, 6.0, 0.1) == pytest.approx(2.0 + 20 * 1.0)


def test_block_bootstrap_detects_and_ignores():
    rng = np.random.default_rng(1)
    iso = np.repeat([f"C{i}" for i in range(40)], 4)
    y = rng.normal(50, 5, len(iso))
    df = pd.DataFrame({"iso3": iso, "deprivation": y})
    df["good"] = y + rng.normal(0, 0.5, len(y))
    df["bad"] = y + rng.normal(0, 2.0, len(y))
    df["twin"] = y + rng.normal(0, 0.5, len(y))
    assert M.paired_country_bootstrap(df, "good", "bad", n_boot=2000)["p_boot"] < 0.01


def test_block_bootstrap_size_under_null():
    """Two equally good forecasters: false-positive rate should be near 5%."""
    rej = []
    for seed in range(150):
        rng = np.random.default_rng(seed)
        iso = np.repeat([f"C{i}" for i in range(48)], 4)
        shock = np.repeat(rng.normal(0, 1, 48), 4)  # country-level error correlation
        y = rng.normal(50, 5, len(iso))
        df = pd.DataFrame({"iso3": iso, "deprivation": y,
                           "a": y + shock + rng.normal(0, 1, len(y)), "b": y + shock + rng.normal(0, 1, len(y))})
        rej.append(M.paired_country_bootstrap(df, "a", "b", n_boot=1000, seed=seed)["p_boot"] < 0.05)
    assert 0.01 <= np.mean(rej) <= 0.11


def test_holm_monotone():
    p = pd.Series([0.01, 0.04, 0.03], index=list("abc"))
    adj = M.holm(p)
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_features_have_no_lookahead():
    from safe_africa import features as F
    rows = []
    for iso in ("AAA", "BBB"):
        for t in range(2000, 2010):
            rows.append({"iso3": iso, "country": iso, "income_group": "x", "year": t, "deprivation": 100 - 5 * (t - 2000),
                         **{v: float(t) for v in ["gdp_pc", "unemployment", "internet", "rural_share", "population", "inflation",
                                                  "renewable_share", "life_expectancy", "child_mortality", "water", "sanitation",
                                                  "mobile", "pop_growth", "poverty"]}, "access": 5 * (t - 2000)})
    sup, feats = F.make_supervised(pd.DataFrame(rows))
    assert (sup["lag_gdp_pc"] == sup["year"] - 1).all()  # every predictor comes from year t-1
    assert np.allclose(sup["lag_deprivation"] - sup["deprivation"], 5)
    assert np.allclose(sup.loc[sup["year"] >= 2002, "trend_pred"], sup.loc[sup["year"] >= 2002, "deprivation"])
