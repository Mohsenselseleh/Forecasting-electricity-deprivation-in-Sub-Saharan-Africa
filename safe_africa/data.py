"""Download World Development Indicators and build the country-year panel.

Uses the public World Bank v2 REST API directly (no API key, no wbgapi
dependency). Raw responses are cached to data/raw with a snapshot date so a
run can be reproduced exactly even after the World Bank revises its series.
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd
import requests

from . import config as C

API = "https://api.worldbank.org/v2"


def _get(url: str, params: dict, retries: int = 4) -> list:
    params = {"format": "json", "per_page": 20000, **params}
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            payload = r.json()
            if not isinstance(payload, list) or len(payload) < 2:
                raise ValueError(f"Unexpected payload from {url}: {str(payload)[:200]}")
            meta, rows = payload[0], payload[1] or []
            pages = int(meta.get("pages", 1))
            for page in range(2, pages + 1):
                more = requests.get(url, params={**params, "page": page}, timeout=60).json()[1]
                rows.extend(more or [])
            return rows
        except Exception:  # noqa: BLE001 - network is flaky; retry with backoff
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return []


def fetch_countries() -> pd.DataFrame:
    """Non-aggregate economies in the World Bank Sub-Saharan Africa region."""
    rows = _get(f"{API}/country", {"region": C.REGION})
    df = pd.DataFrame(
        {
            "iso3": r["id"],
            "country": r["name"],
            "income_group": r["incomeLevel"]["value"],
            "lending": r["lendingType"]["value"],
            "capital": r["capitalCity"],
            "lon": float(r["longitude"]) if r["longitude"] else np.nan,
            "lat": float(r["latitude"]) if r["latitude"] else np.nan,
        }
        for r in rows
        if r["region"]["id"] == C.REGION
    )
    return df.sort_values("iso3").reset_index(drop=True)


def fetch_indicator(code: str, iso3s: list[str]) -> pd.DataFrame:
    rows = _get(
        f"{API}/country/{';'.join(iso3s)}/indicator/{code}",
        {"date": f"{C.YEAR_START}:{C.YEAR_END}"},
    )
    return pd.DataFrame(
        {"iso3": r["countryiso3code"], "year": int(r["date"]), "value": r["value"]}
        for r in rows
    )


def download(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (countries, long-format indicators), using the cache unless force."""
    C.ensure_dirs()
    f_c, f_i, f_m = (C.DATA_RAW / n for n in ("countries.csv", "wdi_long.csv", "snapshot.json"))
    if f_c.exists() and f_i.exists() and not force:
        return pd.read_csv(f_c), pd.read_csv(f_i)

    countries = fetch_countries()
    iso3s = countries["iso3"].tolist()
    frames = []
    for code, name in C.INDICATORS.items():
        df = fetch_indicator(code, iso3s)
        df["indicator"] = name
        frames.append(df)
        print(f"  {code:<18} {name:<16} {df['value'].notna().sum():>5} values")
    long = pd.concat(frames, ignore_index=True)
    countries.to_csv(f_c, index=False)
    long.to_csv(f_i, index=False)
    f_m.write_text(
        json.dumps(
            {
                "source": "World Bank World Development Indicators, v2 API",
                "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "region": C.REGION,
                "years": [C.YEAR_START, C.YEAR_END],
                "indicators": C.INDICATORS,
                "n_countries": len(countries),
            },
            indent=2,
        )
    )
    return countries, long


def build_panel(countries: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Balanced country x year panel with the derived deprivation target."""
    wide = long.pivot_table(index=["iso3", "year"], columns="indicator", values="value")
    grid = pd.MultiIndex.from_product(
        [countries["iso3"], range(C.YEAR_START, C.YEAR_END + 1)], names=["iso3", "year"]
    )
    panel = wide.reindex(grid).reset_index()
    panel = panel.merge(countries[["iso3", "country", "income_group"]], on="iso3", how="left")
    panel[C.TARGET] = 100.0 - panel["access"]
    cols = ["iso3", "country", "income_group", "year", C.TARGET] + [
        v for v in C.INDICATORS.values() if v != "access"
    ]
    return panel[cols + ["access"]].sort_values(["iso3", "year"]).reset_index(drop=True)


def load_panel(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    countries, long = download(force=force)
    panel = build_panel(countries, long)
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(C.DATA_PROCESSED / "panel.csv", index=False)
    return countries, panel
