"""Every experiment in the paper, each writing tidy CSVs to results/.

Run order (scripts/run_all.py):
  1. tune            expanding-window CV on target years <= 2020
  2. replicate       manuscript protocol: fixed hyperparameters, train <= 2017
  3. main            tuned models refit on <= 2020, one-step test on 2021-2024 (matched rows)
  4. backtest        rolling origin, refit every year, one-step forecasts 2010-2024
  5. significance    paired country-block bootstrap, Wilcoxon, cluster-robust DM t; Holm
  6. ablation        full vs lag-only vs covariates-only, level vs change target
  7. conformal       split / normalised / Mondrian / rolling / ACI intervals at 80/90/95%
  8. horizons        recursive multi-step backtest h=1..6 with horizon-wise conformal
  9. projections     2025-2030 with intervals, population-weighted & people-without-access
 10. explain         TreeSHAP (XGBoost), standardised Ridge coefficients
 11. equity          errors and coverage by income group, deprivation tier, country
 12. holdout         leave-countries-out generalisation (GroupKFold)
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config as C
from . import conformal as CP
from . import data, features
from . import metrics as M
from . import models as Z

LAG = Z.LAG
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731


def save(df: pd.DataFrame, name: str):
    df.to_csv(C.RESULTS / f"{name}.csv", index=False)
    return df


class Benchmark:
    def __init__(self, fast: bool = False):
        C.ensure_dirs()
        self.fast = fast
        self.countries, self.panel = data.load_panel()
        self.sup, self.feats = features.make_supervised(self.panel)
        self.seq_idx = features.add_sequences(self.sup, self.feats)
        self.sup["seq_ok"] = (self.seq_idx >= 0).all(1)
        self.sup = self.sup.merge(self.countries[["iso3", "lat", "lon"]], on="iso3", how="left")
        self.params: dict[str, dict] = {}
        self.summary: dict = {}
        if fast:
            Z.MLP.n_seeds = Z.LSTM.n_seeds = 2
        f = C.RESULTS / "tuned_params.json"
        if f.exists():  # reuse earlier tuning when `tune` is not among the steps
            self.params = {k: {a: (tuple(b) if isinstance(b, list) else b) for a, b in v.items()}
                           for k, v in json.loads(f.read_text()).items()}

    # -------------------------------------------------------------- helpers
    def models(self, names=None):
        ms = Z.zoo(self.feats)
        for m in ms:
            if m.needs_seq:
                m.set_sequences(self.sup, self.seq_idx)
            if m.name in self.params:
                m.params = {**m.params, **self.params[m.name]}
            if self.fast and m.needs_seq:
                m.params.setdefault("epochs", 40)
        return [m for m in ms if names is None or m.name in names]

    def fitpred(self, model, train, target):
        return model.clone().fit(train).predict(target)

    # -------------------------------------------------------------- 1. tuning
    def tune(self):
        log("tune: expanding-window CV, cutoffs", C.CV_CUTOFFS)
        dev = self.sup[self.sup["year"] <= C.VAL_YEARS[1]]
        rows = []
        for m in self.models():
            grid = getattr(m, "grid", None)
            if not grid:
                continue
            if m.needs_seq:  # LSTM: one training run per fold, scored at each epoch checkpoint
                eps = grid["epochs"]
                fold = {e: [] for e in eps}
                for cut in C.CV_CUTOFFS:
                    tr = dev[dev["year"] <= cut]
                    va = dev[dev["year"].between(cut + 1, cut + C.CV_HORIZON)]
                    for e, pr in m.clone().cv_path(tr, va, eps).items():
                        fold[e].append(np.abs(va[C.TARGET] - pr).mean())
                for e in eps:
                    rows.append({"model": m.name, "params": json.dumps({"epochs": e}), "cv_mae": np.mean(fold[e]),
                                 **{f"fold_{c}": v for c, v in zip(C.CV_CUTOFFS, fold[e])}})
                best = min((r for r in rows if r["model"] == m.name), key=lambda r: r["cv_mae"])
                self.params[m.name] = json.loads(best["params"])
                log(f"  {m.name:<22} best {best['params']}  CV MAE {best['cv_mae']:.4f}")
                continue
            combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
            for p in combos:
                maes = []
                for cut in C.CV_CUTOFFS:
                    tr = dev[dev["year"] <= cut]
                    va = dev[dev["year"].between(cut + 1, cut + C.CV_HORIZON)]
                    pr = m.clone(**p).fit(tr).predict(va)
                    maes.append(np.abs(va[C.TARGET] - pr).mean())
                rows.append({"model": m.name, "params": json.dumps(p, default=str), "cv_mae": np.mean(maes),
                             **{f"fold_{c}": v for c, v in zip(C.CV_CUTOFFS, maes)}})
            best = min((r for r in rows if r["model"] == m.name), key=lambda r: r["cv_mae"])
            self.params[m.name] = {k: (tuple(v) if isinstance(v, list) else v) for k, v in json.loads(best["params"]).items()}
            log(f"  {m.name:<22} best {best['params']}  CV MAE {best['cv_mae']:.4f}")
        cv = save(pd.DataFrame(rows), "cv_grid")
        save(cv.loc[cv.groupby("model")["cv_mae"].idxmin()].sort_values("cv_mae"), "cv_best")
        (C.RESULTS / "tuned_params.json").write_text(json.dumps(self.params, indent=2, default=str))

    # -------------------------------------------------------------- 2. replicate manuscript protocol
    def replicate(self):
        log("replicate: manuscript protocol (fixed params, train <= 2017)")
        tr = self.sup[self.sup["split"] == "train"]
        ev = self.sup[self.sup["split"].isin(["val", "test"])].copy()
        names = ["Persistence", "Historical trend", "AR(1)", "Ridge", "Random Forest", "XGBoost", "LightGBM", "MLP"]
        saved, self.params = self.params, {}
        for m in self.models(names):
            ev[m.name] = m.clone().fit(tr).predict(ev)
        self.params = saved
        scale = M.scale_by_country(self.sup, C.TRAIN_YEARS[1])
        out = []
        for split in ("val", "test"):
            t = M.score_table(ev[ev["split"] == split], names, scale)
            t.insert(0, "split", split)
            out.append(t)
        save(pd.concat(out), "replication")

    # -------------------------------------------------------------- 3. main matched test
    def main(self):
        log("main: tuned, refit on <= 2020, test 2021-2024")
        tr = self.sup[self.sup["year"] <= C.VAL_YEARS[1]]
        te = self.sup[self.sup["split"] == "test"].copy()
        assert te["seq_ok"].all(), "matched evaluation requires full LSTM windows on all test rows"
        self.names = []
        for m in self.models():
            t0 = time.time()
            te[m.name] = m.clone().fit(tr).predict(te)
            self.names.append(m.name)
            log(f"  {m.name:<22} MAE {np.abs(te[C.TARGET] - te[m.name]).mean():.4f}  ({time.time() - t0:.1f}s)")
        save(te, "preds_test")
        scale = M.scale_by_country(self.sup, C.VAL_YEARS[1])
        tab = M.score_table(te, self.names, scale).sort_values("MAE")
        fam = {m.name: m.family for m in self.models()}
        tab.insert(1, "family", tab["model"].map(fam))
        tab.insert(2, "target", np.where(tab["model"].str.contains("Δ"), "change", "level"))
        save(tab, "main_results")
        self.te = te
        self.summary["main_best"] = tab.iloc[0]["model"]
        self.summary["main_table"] = tab.round(4).to_dict("records")

    # -------------------------------------------------------------- 4. rolling backtest
    def backtest(self, first=2010):
        log(f"backtest: rolling origin, refit annually, {first}-{C.TEST_YEARS[1]}")
        frames = []
        for T in range(first, C.TEST_YEARS[1] + 1):
            tr = self.sup[self.sup["year"] < T]
            te = self.sup[self.sup["year"] == T].copy()
            for m in self.models():
                te[m.name] = m.clone().fit(tr).predict(te)
            frames.append(te)
            log(f"  year {T}: {len(te)} rows")
        bt = pd.concat(frames)
        bt["lstm_covered"] = bt["seq_ok"]
        save(bt, "preds_backtest")
        scale = M.scale_by_country(self.sup, first - 1)
        tabs = []
        for label, d in (("2010-2024", bt), ("2010-2020", bt[bt["year"] <= 2020]), ("2021-2024", bt[bt["year"] >= 2021])):
            t = M.score_table(d, self.names, scale)
            t.insert(0, "period", label)
            tabs.append(t)
        save(pd.concat(tabs), "backtest_results")
        save(
            bt.groupby("year").apply(lambda g: pd.Series({n: np.abs(g[C.TARGET] - g[n]).mean() for n in self.names}))
            .reset_index(), "backtest_by_year",
        )
        self.bt = bt

    # -------------------------------------------------------------- 5. significance
    def significance(self):
        log("significance: paired country-block bootstrap")
        rows = []
        for label, d in (("test 2021-2024 (fixed origin)", self.te), ("backtest 2010-2024 (rolling)", self.bt)):
            mae = {n: np.abs(d[C.TARGET] - d[n]).mean() for n in self.names}
            best = min(mae, key=mae.get)
            pairs = [("AR(1)", "Ridge")] + [(best, n) for n in self.names if n != best]
            sub = []
            for a, b in pairs:
                for loss in ("abs", "sq"):
                    r = M.paired_country_bootstrap(d, a, b, loss)
                    r["sample"] = label
                    r["vs_best"] = a == best and (a, b) != ("AR(1)", "Ridge")
                    sub.append(r)
            sub = pd.DataFrame(sub)
            for loss in ("abs", "sq"):
                m = sub["vs_best"] & (sub["loss"] == loss)
                sub.loc[m, "p_holm"] = M.holm(sub.loc[m, "p_cluster"]).to_numpy()
            rows.append(sub)
        sig = save(pd.concat(rows), "significance")
        key = sig[(sig["a"] == "AR(1)") & (sig["b"] == "Ridge")]
        self.summary["ar1_vs_ridge"] = key.round(5).to_dict("records")

    # -------------------------------------------------------------- 6. ablation
    def ablation(self):
        log("ablation: feature sets x target parameterisation")
        tr = self.sup[self.sup["year"] <= C.VAL_YEARS[1]]
        te = self.sup[self.sup["split"] == "test"].copy()
        sets = {
            "full (lag + 13 covariates)": self.feats,
            "lag-only": [LAG],
            "covariates-only (no lag)": [f for f in self.feats if f != LAG],
        }
        scale = M.scale_by_country(self.sup, C.VAL_YEARS[1])
        rows = []
        for sname, fs in sets.items():
            for cls in (Z.RidgeM, Z.RF, Z.XGB, Z.LGBM):
                for variant in (cls, Z.delta(cls)):
                    if sname.startswith("covariates") and variant.target == "delta":
                        pass  # still valid: predicts change from covariates, adds lag back
                    m = variant(fs)
                    m.params = dict(self.params.get(m.name, {}))
                    col = f"{m.name}|{sname}"
                    te[col] = m.fit(tr).predict(te)
                    r = M.score_table(te, [col], scale).iloc[0].to_dict()
                    r.update(model=m.name, features=sname, target=m.target)
                    rows.append(r)
        save(pd.DataFrame(rows), "ablation")

    # -------------------------------------------------------------- 7. conformal
    def conformal(self, interval_models=None):
        log("conformal: split / normalised / Mondrian / rolling / ACI")
        interval_models = interval_models or ["Persistence", "Drift", "AR(1)", "Ridge", "Ridge (Δ)",
                                              "XGBoost (Δ)", "LightGBM (Δ)", "LSTM (Δ)"]
        # split conformal: fit on train, calibrate on val, test on test
        tr = self.sup[self.sup["split"] == "train"]
        cal = self.sup[self.sup["split"] == "val"].copy()
        te = self.sup[self.sup["split"] == "test"].copy()
        for m in self.models(interval_models):
            m = m.clone().fit(tr)
            cal[m.name], te[m.name] = m.predict(cal), m.predict(te)
        hist = self.bt[self.bt["year"] < C.TEST_YEARS[0]]
        bt_te = self.bt[self.bt["year"] >= C.TEST_YEARS[0]]
        rows, cells, traces = [], [], []
        for name in interval_models:
            for alpha in C.ALPHAS:
                variants = {
                    "split": (te, *CP.split(cal, te, name, alpha)),
                    "split-normalised": (te, *CP.split(cal, te, name, alpha, normalised=True)),
                    "mondrian-normalised": (te, *CP.mondrian(cal, te, name, alpha)),
                    "rolling-normalised": (bt_te, *CP.rolling(hist, bt_te, name, alpha)),
                    "rolling-5y-normalised": (bt_te, *CP.rolling(hist, bt_te, name, alpha, window=5)),
                }
                lo, hi, tr_ = CP.aci(hist, bt_te, name, alpha)
                variants["aci-normalised"] = (bt_te, lo, hi)
                tr_["model"], tr_["alpha"] = name, alpha
                traces.append(tr_)
                for method, (d, lo, hi) in variants.items():
                    y = d[C.TARGET].to_numpy()
                    rows.append({"model": name, "method": method, "alpha": alpha, "nominal": 1 - alpha,
                                 **CP.evaluate(y, lo, hi, alpha)})
                    cells.append(pd.DataFrame({
                        "model": name, "method": method, "alpha": alpha, "iso3": d["iso3"].to_numpy(),
                        "year": d["year"].to_numpy(), "tier": d["tier"].to_numpy(),
                        "income_group": d["income_group"].to_numpy(), "y": y,
                        "pred": d[name].to_numpy(), "lo": lo, "hi": hi,
                    }))
        save(pd.DataFrame(rows), "conformal_summary")
        cells = pd.concat(cells)
        cells["covered"] = (cells["y"] >= cells["lo"]) & (cells["y"] <= cells["hi"])
        cells["width"] = cells["hi"] - cells["lo"]
        save(cells, "conformal_intervals")
        for by in ("tier", "year", "income_group", "iso3"):
            g = cells.groupby(["model", "method", "alpha", by]).agg(
                coverage=("covered", "mean"), width=("width", "mean"), n=("covered", "size")).reset_index()
            save(g, f"conformal_by_{by}")
        save(pd.concat(traces), "aci_trace")

    # -------------------------------------------------------------- 8/9. horizons + projections
    def _state(self, origin: int) -> pd.DataFrame:
        """Per-country feature row describing the world as of `origin` (frozen covariates)."""
        p = self.panel[self.panel["year"] <= origin].sort_values(["iso3", "year"])
        rows = []
        variables = [f[4:] for f in self.feats]
        for iso, g in p.groupby("iso3"):
            last = g[g["year"] == origin]
            if last.empty or pd.isna(last[C.TARGET].iloc[0]):
                continue
            dep = g[C.TARGET].to_numpy()
            yrs = g["year"].to_numpy()
            d = np.diff(dep)
            recent = d[~np.isnan(d)][-C.TREND_WINDOW:]
            m = ~np.isnan(dep)
            hy, hd = yrs[m][-C.TREND_WINDOW:], dep[m][-C.TREND_WINDOW:]
            slope, icpt = np.polyfit(hy, hd, 1) if len(hd) >= 2 else (0.0, hd[-1])
            r = {f"lag_{v}": last[v].iloc[0] for v in variables}
            r |= {"iso3": iso, "origin": origin, "drift": recent.mean() if len(recent) else 0.0,
                  "vol": max(np.abs(recent).mean() if len(recent) else np.nan, 0.25),
                  "slope": slope, "icpt": icpt, "population": last["population"].iloc[0],
                  "pop_growth5": g["pop_growth"].dropna().tail(5).mean()}
            rows.append(r)
        s = pd.DataFrame(rows)
        s["vol"] = s["vol"].fillna(s["vol"].median())
        return s

    def _recursive(self, model, state: pd.DataFrame, H: int) -> pd.DataFrame:
        cur = state.copy()
        out = []
        for h in range(1, H + 1):
            cur["year"] = cur["origin"] + h
            cur["trend_pred"] = cur["icpt"] + cur["slope"] * cur["year"]
            cur[C.TARGET] = np.nan
            pred = model.predict(cur)
            out.append(pd.DataFrame({"iso3": cur["iso3"], "origin": cur["origin"], "h": h,
                                     "year": cur["year"], "pred": pred, "vol": cur["vol"]}))
            cur[LAG] = pred
        return pd.concat(out)

    HORIZON_MODELS = ["Persistence", "Drift", "Historical trend", "AR(1)", "Ridge", "Ridge (Δ)",
                      "XGBoost (Δ)", "LightGBM (Δ)"]

    def horizons(self, first_origin=2008):
        log("horizons: recursive multi-step backtest with frozen covariates")
        truth = self.panel[["iso3", "year", C.TARGET]].rename(columns={C.TARGET: "y"})
        frames = []
        for o in range(first_origin, C.TEST_YEARS[1]):
            state = self._state(o)
            tr = self.sup[self.sup["year"] <= o]
            for m in self.models(self.HORIZON_MODELS):
                f = self._recursive(m.clone().fit(tr), state, C.MAX_HORIZON)
                f["model"] = m.name
                frames.append(f)
        hb = pd.concat(frames).merge(truth, on=["iso3", "year"], how="left").dropna(subset=["y"])
        hb["abs_err"] = (hb["y"] - hb["pred"]).abs()
        hb["score"] = hb["abs_err"] / hb["vol"]
        save(hb, "horizon_backtest")
        save(hb.groupby(["model", "h"]).agg(MAE=("abs_err", "mean"), n=("abs_err", "size")).reset_index(), "horizon_mae")
        # horizon-wise conformal: calibrate on target years <= 2020, evaluate on 2021-2024
        rows = []
        for (name, h), g in hb.groupby(["model", "h"]):
            cal, ev = g[g["year"] <= C.VAL_YEARS[1]], g[g["year"] >= C.TEST_YEARS[0]]
            if ev.empty:
                continue
            for alpha in C.ALPHAS:
                for norm in (False, True):
                    q = CP.cq((cal["score"] if norm else cal["abs_err"]).to_numpy(), alpha)
                    half = q * ev["vol"] if norm else q
                    lo, hi = CP.interval(ev["pred"].to_numpy(), np.asarray(half))
                    rows.append({"model": name, "h": h, "alpha": alpha, "normalised": norm, "n_cal": len(cal),
                                 "n_eval": len(ev), **CP.evaluate(ev["y"], lo, hi, alpha)})
        save(pd.DataFrame(rows), "horizon_conformal")
        self.hb = hb
        # primary projection model = lowest MAE averaged over horizons 1..6 in the backtest
        hm = hb.groupby("model")["abs_err"].mean().sort_values()
        self.summary["horizon_mae_avg"] = hm.round(4).to_dict()
        self.primary = hm.index[0]
        self.summary["projection_model"] = self.primary
        log(f"  primary projection model: {self.primary}")

    def projections(self):
        log("projections: 2025-2030 with horizon-wise normalised conformal intervals")
        origin = C.TEST_YEARS[1]
        state = self._state(origin)
        frames = []
        for m in self.models(self.HORIZON_MODELS):
            f = self._recursive(m.clone().fit(self.sup), state, C.MAX_HORIZON)
            f["model"] = m.name
            hb = self.hb[self.hb["model"] == m.name]
            for alpha in C.ALPHAS:
                q = hb.groupby("h")["score"].apply(lambda s: CP.cq(s.to_numpy(), alpha))
                half = f["h"].map(q) * f["vol"]
                f[f"lo{int(100 * (1 - alpha))}"], f[f"hi{int(100 * (1 - alpha))}"] = CP.interval(f["pred"].to_numpy(), half.to_numpy())
            frames.append(f)
        pr = pd.concat(frames).merge(state[["iso3", "population", "pop_growth5"]], on="iso3")
        pr["pop_proj"] = pr["population"] * (1 + pr["pop_growth5"] / 100) ** pr["h"]
        for c in ("pred", "lo80", "hi80", "lo90", "hi90", "lo95", "hi95"):
            pr[f"people_{c}"] = pr[c] / 100 * pr["pop_proj"]
        pr = pr.merge(self.countries[["iso3", "country", "income_group"]], on="iso3")
        save(pr, "projections")
        # regional aggregates
        agg = pr.groupby(["model", "year"]).apply(lambda g: pd.Series({
            "unweighted_mean": g["pred"].mean(),
            "pop_weighted": np.average(g["pred"], weights=g["pop_proj"]),
            "people_without_m": g["people_pred"].sum() / 1e6,
            # conservative envelope: every country at its bound simultaneously
            "people_lo90_m": g["people_lo90"].sum() / 1e6, "people_hi90_m": g["people_hi90"].sum() / 1e6,
            "population_m": g["pop_proj"].sum() / 1e6,
        })).reset_index()
        save(agg, "projection_aggregates")
        hist = self.panel.dropna(subset=[C.TARGET]).groupby("year").apply(lambda g: pd.Series({
            "unweighted_mean": g[C.TARGET].mean(),
            "pop_weighted": np.average(g[C.TARGET], weights=g["population"]),
            "people_without_m": (g[C.TARGET] / 100 * g["population"]).sum() / 1e6,
            "n_countries": len(g),
        })).reset_index()
        save(hist, "history_aggregates")
        p = pr[(pr["model"] == self.primary) & (pr["year"] == 2030)].sort_values("pred", ascending=False)
        self.summary["projection_2030_top10"] = p[["iso3", "country", "pred", "lo90", "hi90", "people_pred"]].head(10).round(2).to_dict("records")
        a = agg[(agg["model"] == self.primary)].set_index("year")
        self.summary["projection_aggregates"] = a.round(3).reset_index().to_dict("records")
        self.summary["history_2024"] = hist[hist["year"] == 2024].round(3).to_dict("records")

    # -------------------------------------------------------------- 10. explain
    def explain(self):
        log("explain: TreeSHAP + Ridge coefficients")
        tr = self.sup[self.sup["year"] <= C.VAL_YEARS[1]]
        te = self.sup[self.sup["split"] == "test"]
        rows = []
        for cls in (Z.XGB, Z.delta(Z.XGB)):
            m = cls(self.feats)
            m.params = dict(self.params.get(m.name, {}))
            m.fit(tr)
            sv = m.shap_values(te)
            for f, v in zip(self.feats, np.abs(sv).mean(0)):
                rows.append({"model": m.name, "method": "mean |TreeSHAP| (test)", "feature": f, "importance": v})
            if cls is Z.XGB:
                shap_df = pd.DataFrame(sv, columns=self.feats)
                shap_df[["iso3", "year"]] = te[["iso3", "year"]].to_numpy()
                save(shap_df, "shap_xgb_test")
        for cls in (Z.RidgeM, Z.delta(Z.RidgeM)):
            m = cls(self.feats)
            m.params = dict(self.params.get(m.name, {}))
            m.fit(tr)
            for f, v in m.coefficients().items():
                rows.append({"model": m.name, "method": "standardised coefficient", "feature": f, "importance": v})
        save(pd.DataFrame(rows), "explainability")

    # -------------------------------------------------------------- 11. equity
    def equity(self):
        log("equity: errors by income group, tier, country")
        te = self.te
        out = []
        for by in ("income_group", "tier", "iso3"):
            for n in self.names:
                g = te.groupby(by).apply(lambda d: pd.Series({
                    "MAE": np.abs(d[C.TARGET] - d[n]).mean(),
                    "Bias": (d[n] - d[C.TARGET]).mean(),
                    "n": len(d),
                })).reset_index().rename(columns={by: "group"})
                g["by"], g["model"] = by, n
                out.append(g)
        eq = save(pd.concat(out), "equity")
        # bootstrap CI for low-income minus other MAE gap, for the best model
        best = self.summary["main_best"]
        d = te.assign(err=np.abs(te[C.TARGET] - te[best]), low=te["income_group"].eq("Low income"))
        cty = d.groupby("iso3").agg(s=("err", "sum"), n=("err", "size"), low=("low", "first"))
        rng = np.random.default_rng(C.SEED)
        gaps = []
        L, O = cty[cty["low"]], cty[~cty["low"]]
        for _ in range(C.N_BOOT):
            a = L.iloc[rng.integers(0, len(L), len(L))]
            b = O.iloc[rng.integers(0, len(O), len(O))]
            gaps.append(a["s"].sum() / a["n"].sum() - b["s"].sum() / b["n"].sum())
        obs = L["s"].sum() / L["n"].sum() - O["s"].sum() / O["n"].sum()
        self.summary["equity_gap_low_income"] = {"model": best, "gap": round(obs, 4),
                                                 "ci95": [round(x, 4) for x in np.percentile(gaps, [2.5, 97.5])],
                                                 "n_low": int(len(L)), "n_other": int(len(O))}
        return eq

    # -------------------------------------------------------------- 12. country holdout
    def holdout(self, k=6):
        log("holdout: leave-countries-out GroupKFold")
        names = ["Persistence", "Drift", "AR(1)", "Ridge", "Ridge (Δ)", "XGBoost", "XGBoost (Δ)", "LightGBM (Δ)"]
        d = self.sup.copy()
        for name in names:
            d[name] = np.nan
        for tr_i, te_i in GroupKFold(n_splits=k).split(d, groups=d["iso3"]):
            for m in self.models(names):
                d.loc[d.index[te_i], m.name] = m.clone().fit(d.iloc[tr_i]).predict(d.iloc[te_i])
        scale = M.scale_by_country(self.sup, C.TEST_YEARS[1])
        save(M.score_table(d, names, scale).sort_values("MAE"), "holdout_results")

    # -------------------------------------------------------------- overview
    def describe(self):
        p, s = self.panel, self.sup
        miss = p[[v for v in C.INDICATORS.values() if v != "access"]].isna().mean().round(4)
        self.summary["data"] = {
            "n_countries": int(p["iso3"].nunique()), "panel_rows": int(len(p)),
            "observed_target": int(p[C.TARGET].notna().sum()),
            "target_mean": round(p[C.TARGET].mean(), 2), "target_sd": round(p[C.TARGET].std(), 2),
            "supervised_rows": int(len(s)), "split_rows": s["split"].value_counts().to_dict(),
            "features": self.feats, "missingness": miss.to_dict(),
            "snapshot": json.loads((C.DATA_RAW / "snapshot.json").read_text()) if (C.DATA_RAW / "snapshot.json").exists() else {},
        }
        save(s, "supervised")

    def run(self, steps=None):
        steps = steps or ["describe", "tune", "replicate", "main", "backtest", "significance", "ablation",
                          "conformal", "horizons", "projections", "explain", "equity", "holdout"]
        t0 = time.time()
        for st in steps:
            getattr(self, st)()
        self.summary["params"] = self.params
        self.summary["runtime_s"] = round(time.time() - t0, 1)
        self.summary["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (C.RESULTS / "summary.json").write_text(json.dumps(self.summary, indent=2, default=str))
        log(f"done in {self.summary['runtime_s']}s")
