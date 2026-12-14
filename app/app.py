"""SAFE-Africa results explorer.

    streamlit run app/app.py

Reads only the files written by `python scripts/run_all.py`, so every number on
screen is the number in results/. Nothing here is hard-coded except the
manuscript's draft Table 2, shown for the replication check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# ------------------------------------------------------------------ palette (validated reference instance)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAMILY = {"baseline": "#8a8a8a", "statistical": "#257de0", "ml": "#f47230", "neural": "#00b894"}
FAMILY_LABEL = {"baseline": "Naive baseline", "statistical": "Statistical", "ml": "Tree ensemble", "neural": "Neural"}
BLUE_SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BAND = {"95": "rgba(37,125,224,0.12)", "90": "rgba(37,125,224,0.20)", "80": "rgba(37,125,224,0.30)"}
GOOD, CRIT = "#0aac23", "#dc3c3d"
MANUSCRIPT_T2 = {  # draft manuscript Table 2 (test MAE), for the replication check only
    "AR(1)": 1.5570, "Ridge": 1.5577, "Historical trend": 1.7137, "Persistence": 2.0474,
    "Random Forest": 2.1515, "LightGBM": 2.3211, "XGBoost": 2.8552, "MLP": 3.7939,
}

st.set_page_config(page_title="SAFE-Africa · Electricity deprivation benchmark", page_icon="⚡", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:1.6rem;max-width:1280px}
    h1,h2,h3{letter-spacing:-0.01em}
    .hero{font-size:2.3rem;font-weight:650;line-height:1.1;color:#191919}
    .hero-sub{color:#666;font-size:.86rem;margin-top:.2rem}
    .tile{border:1px solid rgba(11,11,11,.10);border-radius:10px;padding:14px 16px;background:#fff;height:100%}
    .tile-label{color:#666;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}
    .finding{border-left:3px solid #257de0;padding:.35rem .8rem;margin:.45rem 0;background:#f7faff;border-radius:0 6px 6px 0}
    .warnbox{border-left:3px solid #f18a59;padding:.35rem .8rem;margin:.45rem 0;background:#fff7f2;border-radius:0 6px 6px 0}
    .muted{color:#666;font-size:.85rem}
    </style>""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data
@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


@st.cache_data
def summary() -> dict:
    return json.loads((RES / "summary.json").read_text())


@st.cache_data
def panel() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "panel.csv")


def has(name: str) -> bool:
    return (RES / f"{name}.csv").exists()


if not (RES / "summary.json").exists():
    st.error("No results yet. Run `python scripts/run_all.py` from the repository root, then reload.")
    st.stop()

S = summary()
MAIN = load("main_results")
FAM = dict(zip(MAIN["model"], MAIN["family"]))


def style(fig: go.Figure, h=380, legend=True, **kw) -> go.Figure:
    fig.update_layout(
        height=h, margin=dict(l=8, r=8, t=36, b=8), plot_bgcolor="#fff", paper_bgcolor="#fff",
        font=dict(family="system-ui,-apple-system,Segoe UI,sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor="#fff", bordercolor=AXIS, font_color=INK),
        showlegend=legend, legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK2)), **kw,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK2), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK2), zeroline=False)
    return fig


def fmt(x, d=2):
    return f"{x:,.{d}f}"


def tile(col, label, value, sub=""):
    col.markdown(f"<div class='tile'><div class='tile-label'>{label}</div><div class='hero'>{value}</div>"
                 f"<div class='hero-sub'>{sub}</div></div>", unsafe_allow_html=True)


def mae_of(name):
    r = MAIN[MAIN["model"] == name]
    return float(r["MAE"].iloc[0]) if len(r) else np.nan


# ------------------------------------------------------------------ navigation
PAGES = ["Overview", "Benchmark", "Significance", "Ablation", "Uncertainty", "Country explorer",
         "2030 outlook", "Explainability", "Equity audit", "Data & methods"]
with st.sidebar:
    st.markdown("### ⚡ SAFE-Africa")
    st.caption("Uncertainty-aware benchmark for forecasting electricity deprivation in 48 Sub-Saharan African economies")
    page = st.radio("Section", PAGES, label_visibility="collapsed")
    st.divider()
    snap = S.get("data", {}).get("snapshot", {})
    st.caption(f"WDI snapshot: {snap.get('retrieved_utc', '?')[:10]}  \nResults generated: {S.get('generated', '?')}  \n"
               f"Pipeline runtime: {S.get('runtime_s', '?')} s")

proj_model = S.get("projection_model", "Ridge")

# ================================================================== OVERVIEW
if page == "Overview":
    st.title("How well can we forecast who stays in the dark?")
    st.markdown(
        "<span class='muted'>Annual national electricity deprivation (% of people without access) for 48 Sub-Saharan "
        "African economies, 2000–2024, World Bank WDI. Sixteen forecasters, from naive baselines to LSTMs, are scored on the "
        "same rows, on levels *and* on annual changes, with distribution-free prediction intervals whose coverage is "
        "backtested.</span>", unsafe_allow_html=True)

    hist = load("history_aggregates")
    agg = load("projection_aggregates")
    h24 = hist[hist["year"] == hist["year"].max()].iloc[0]
    a30 = agg[(agg["model"] == proj_model) & (agg["year"] == 2030)].iloc[0]
    best = MAIN.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    tile(c1, f"People without electricity, {int(h24['year'])}", f"{h24['people_without_m']:.0f} M",
         f"{int(h24['n_countries'])} countries · WDI access × population")
    tile(c2, "Population-weighted deprivation", f"{h24['pop_weighted']:.1f}%",
         f"unweighted country mean {h24['unweighted_mean']:.1f}%")
    tile(c3, "Projected people without access, 2030", f"{a30['people_without_m']:.0f} M",
         f"{proj_model}; 90% envelope {a30['people_lo90_m']:.0f}–{a30['people_hi90_m']:.0f} M")
    tile(c4, "Best one-step test MAE", f"{best['MAE']:.2f} pp", f"{best['model']} · 2021–2024, {int(best['n'])} rows")

    st.subheader("What the benchmark finds")
    pers, ar1, ridge = mae_of("Persistence"), mae_of("AR(1)"), mae_of("Ridge")
    drift = mae_of("Drift")
    lv = MAIN[MAIN["target"] == "level"].set_index("model")["MAE"]
    ch = MAIN[MAIN["target"] == "change"].set_index("model")["MAE"]
    gains = {m: lv[m] - ch.get(f"{m} (Δ)", np.nan) for m in ["Random Forest", "XGBoost", "LightGBM", "MLP", "LSTM"] if m in lv}
    sig = load("significance")
    k = sig[(sig["a"] == "AR(1)") & (sig["b"] == "Ridge") & (sig["loss"] == "abs")]
    findings = [
        f"**Dynamics dominate.** A country-drift random walk (last value + recent mean change) scores MAE {drift:.2f}, "
        f"against {ar1:.2f} for pooled AR(1), {ridge:.2f} for Ridge with 13 socioeconomic covariates, and {pers:.2f} for persistence.",
        f"**Target parameterisation matters more than model class.** Predicting the annual *change* instead of the level cuts "
        f"MAE for every flexible learner (e.g. " + ", ".join(f"{m} −{g:.2f}" for m, g in gains.items()) + " pp). "
        "Level-trained trees cannot extrapolate past the training range.",
    ]
    for _, r in k.iterrows():
        findings.append(
            f"**AR(1) vs Ridge is not separable** on {r['sample']}: ΔMAE {r['diff']:+.3f} pp, 95% country-block CI "
            f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}], p = {r['p_boot']:.2f}.")
    if has("conformal_summary"):
        cs = load("conformal_summary")
        r = cs[(cs["model"] == proj_model) & (cs["method"] == "rolling-normalised") & (cs["alpha"] == 0.10)]
        if len(r):
            r = r.iloc[0]
            findings.append(f"**Intervals that hold up.** Rolling, volatility-normalised conformal intervals for {proj_model} "
                            f"reach {r['coverage']:.1%} empirical coverage at a 90% target on 2021–2024, mean width {r['width']:.2f} pp.")
    for f in findings:
        st.markdown(f"<div class='finding'>{f}</div>", unsafe_allow_html=True)
    st.markdown("<div class='warnbox'>High R² (≈0.98–0.99 for every model) reflects persistent cross-country "
                "differences in access levels, not skill at predicting change. See the change-based scores in "
                "<b>Benchmark</b>.</div>", unsafe_allow_html=True)

    st.subheader("Electricity deprivation, 2024")
    p = panel()
    yr = st.slider("Year", int(p["year"].min()), int(p["year"].max()), int(p["year"].max()), key="map_year")
    d = p[p["year"] == yr]
    fig = go.Figure(go.Choropleth(
        locations=d["iso3"], z=d["deprivation"], text=d["country"], zmin=0, zmax=100,
        colorscale=[[i / (len(BLUE_SEQ) - 1), c] for i, c in enumerate(BLUE_SEQ)],
        marker_line_color="#ffffff", marker_line_width=0.6,
        colorbar=dict(title="% without<br>access", thickness=10, len=0.7, tickfont=dict(color=INK2)),
        hovertemplate="<b>%{text}</b><br>%{z:.1f}% without electricity<extra></extra>",
    ))
    fig.update_geos(scope="africa", showframe=False, showcoastlines=False, projection_type="mercator",
                    lataxis_range=[-36, 26], lonaxis_range=[-20, 55], bgcolor="#fff", landcolor="#f3f3f3", showland=True)
    st.plotly_chart(style(fig, h=520, legend=False), use_container_width=True)

# ================================================================== BENCHMARK
elif page == "Benchmark":
    st.title("Benchmark: one-step-ahead forecasts, 2021–2024")
    st.markdown("<span class='muted'>All models tuned by expanding-window CV on target years ≤ 2020, refit on ≤ 2020, and scored on "
                "the **same 192 country-years** (matched rows, including the LSTM). Inputs are observed values from year t−1. "
                "“(Δ)” models learn the annual change and add it to last year’s value.</span>", unsafe_allow_html=True)
    lens = st.radio("Score on", ["Levels", "Annual changes"], horizontal=True)
    t = MAIN.copy()
    if lens == "Levels":
        cols, sortby = ["MAE", "RMSE", "R2", "Bias"], "MAE"
        st.caption("Bias = mean(predicted − actual); positive means deprivation is over-predicted (progress under-predicted).")
    else:
        cols, sortby = ["MAE_change", "R2_change", "MASE", "DirAcc"], "MASE"
        st.caption("R²(Δ) is relative to the zero-change forecast (persistence = 0). MASE scales each error by the country’s "
                   "in-sample mean |annual change| (Hyndman & Koehler 2006), so slow- and fast-moving countries weigh equally. "
                   "DirAcc = share of years where the predicted direction of change is right.")
    t = t.sort_values(sortby, ascending=sortby not in ("R2", "R2_change", "DirAcc"))
    c1, c2 = st.columns([1.05, 1])
    with c1:
        fig = go.Figure()
        for fam, color in FAMILY.items():
            s = t[t["family"] == fam]
            fig.add_bar(y=s["model"], x=s[sortby], orientation="h", name=FAMILY_LABEL[fam], marker_color=color,
                        marker_line_width=0, hovertemplate="<b>%{y}</b><br>" + sortby + " %{x:.4f}<extra></extra>",
                        text=[f"{v:.3f}" for v in s[sortby]], textposition="outside", textfont=dict(color=INK2, size=11))
        fig.update_yaxes(categoryorder="array", categoryarray=t["model"][::-1])
        fig.update_layout(bargap=0.25, xaxis_title=sortby)
        st.plotly_chart(style(fig, h=560), use_container_width=True)
    with c2:
        show = t[["model", "family", "target"] + cols].rename(columns={"family": "type"})
        st.dataframe(show.style.format({c: "{:.4f}" for c in cols}).background_gradient(
            subset=[sortby], cmap="Blues_r" if sortby in ("MAE", "MASE") else "Blues"), hide_index=True, height=590)

    st.subheader("Level-trained vs change-trained")
    pairs = []
    for m in ["Ridge", "Random Forest", "XGBoost", "LightGBM", "MLP", "LSTM"]:
        if m in set(MAIN["model"]) and f"{m} (Δ)" in set(MAIN["model"]):
            pairs.append((m, mae_of(m), mae_of(f"{m} (Δ)")))
    fig = go.Figure()
    for m, a, b in pairs:
        fig.add_trace(go.Scatter(x=[a, b], y=[m, m], mode="lines", line=dict(color=AXIS, width=2), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[p[1] for p in pairs], y=[p[0] for p in pairs], mode="markers", name="level target",
                             marker=dict(size=11, color="#f47230", line=dict(color="#fff", width=2)),
                             hovertemplate="%{y} (level): MAE %{x:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[p[2] for p in pairs], y=[p[0] for p in pairs], mode="markers", name="change target (Δ)",
                             marker=dict(size=11, color="#257de0", line=dict(color="#fff", width=2)),
                             hovertemplate="%{y} (Δ): MAE %{x:.3f}<extra></extra>"))
    for ref, lab in ((mae_of("Persistence"), "Persistence"), (mae_of("Drift"), "Drift")):
        fig.add_vline(x=ref, line=dict(color=INK2, dash="dot", width=1), annotation_text=lab,
                      annotation_font_color=INK2, annotation_position="top")
    fig.update_layout(xaxis_title="Test MAE (pp)")
    st.plotly_chart(style(fig, h=330), use_container_width=True)

    st.subheader("Rolling-origin backtest (refit every year)")
    bty = load("backtest_by_year")
    pick = st.multiselect("Models", [c for c in bty.columns if c != "year"],
                          default=[m for m in ["Persistence", "Drift", "AR(1)", "Ridge", "XGBoost", "XGBoost (Δ)"] if m in bty.columns])
    fig = go.Figure()
    for m in pick:
        fam = FAM.get(m, "baseline")
        dash = "dot" if "(Δ)" in m else "solid"
        fig.add_trace(go.Scatter(x=bty["year"], y=bty[m], name=m, mode="lines+markers",
                                 line=dict(color=FAMILY[fam], width=2, dash=dash), marker=dict(size=7),
                                 hovertemplate=m + " %{x}: MAE %{y:.3f}<extra></extra>"))
    fig.update_layout(yaxis_title="MAE across countries (pp)", hovermode="x unified")
    st.plotly_chart(style(fig, h=360), use_container_width=True)
    st.caption("Colour = model family; dotted = change-target variant. Use the table below for exact values.")
    bt = load("backtest_results")
    per = st.radio("Backtest period", bt["period"].unique().tolist(), horizontal=True)
    st.dataframe(bt[bt["period"] == per].drop(columns="period").sort_values("MAE").style.format(precision=4), hide_index=True)

    st.subheader("Replication of the draft manuscript")
    rep = load("replication")
    r = rep[rep["split"] == "test"][["model", "MAE", "RMSE", "R2"]].copy()
    r["manuscript MAE"] = r["model"].map(MANUSCRIPT_T2)
    r["difference"] = r["MAE"] - r["manuscript MAE"]
    st.dataframe(r.style.format(precision=4), hide_index=True)
    st.caption("Manuscript protocol: fixed hyperparameters, trained on 2001–2017 only. Baselines, AR(1) and Ridge reproduce "
               "exactly; tree ensembles differ slightly (library versions); the manuscript MLP was trained on train+validation.")

# ================================================================== SIGNIFICANCE
elif page == "Significance":
    st.title("Are the differences real?")
    st.markdown("<span class='muted'>Errors are correlated within a country across years, so rows are not independent. "
                "We resample **countries** (blocks) to get confidence intervals for the difference in mean loss, and report "
                "a cluster-robust Diebold–Mariano-type t-test and a Wilcoxon test on the 48 country-mean loss differentials. "
                "Comparisons against the best model are Holm-adjusted.</span>", unsafe_allow_html=True)
    sig = load("significance")
    sample = st.radio("Sample", sig["sample"].unique().tolist(), horizontal=True)
    loss = st.radio("Loss", ["abs", "sq"], format_func={"abs": "absolute error (MAE)", "sq": "squared error (MSE)"}.get, horizontal=True)
    s = sig[(sig["sample"] == sample) & (sig["loss"] == loss)]
    key = s[(s["a"] == "AR(1)") & (s["b"] == "Ridge")].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    tile(c1, "AR(1) − Ridge", f"{key['diff']:+.4f}", "mean loss difference; <0 favours AR(1)")
    tile(c2, "95% country-block CI", f"[{key['ci_lo']:+.3f}, {key['ci_hi']:+.3f}]", f"{int(key['countries'])} countries resampled")
    tile(c3, "p (bootstrap / cluster t)", f"{key['p_boot']:.2f} / {key['p_cluster']:.2f}", f"Wilcoxon p = {key['p_wilcoxon']:.2f}")
    tile(c4, "Countries where AR(1) wins", f"{int(key['countries_a_better'])} / {int(key['countries'])}", "")
    vb = s[s["vs_best"]].sort_values("diff")
    best = vb["a"].iloc[0]
    st.subheader(f"Every model vs the best ({best})")
    fig = go.Figure()
    sigf = vb["p_holm"] < 0.05
    fig.add_trace(go.Scatter(
        x=-vb["diff"], y=vb["b"], mode="markers", name="difference",
        error_x=dict(type="data", symmetric=False, array=-vb["ci_lo"] + vb["diff"], arrayminus=vb["ci_hi"] - vb["diff"],
                     color=AXIS, thickness=2, width=0),
        marker=dict(size=10, color=np.where(sigf, "#257de0", "#ffffff"), line=dict(color="#257de0", width=2)),
        customdata=np.c_[vb["p_holm"], vb["countries_a_better"]],
        hovertemplate="<b>%{y}</b><br>worse than " + best + " by %{x:.3f}<br>Holm p = %{customdata[0]:.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK2, width=1))
    fig.update_yaxes(categoryorder="array", categoryarray=vb["b"][::-1])
    fig.update_layout(xaxis_title=f"Excess mean {'absolute' if loss == 'abs' else 'squared'} error vs {best} (95% country-block CI)")
    st.plotly_chart(style(fig, h=520, legend=False), use_container_width=True)
    st.caption("Filled marker = significant after Holm correction (p < 0.05); hollow = not distinguishable from the best model.")
    st.dataframe(s.drop(columns=["sample", "loss"]).style.format(precision=4), hide_index=True)

# ================================================================== ABLATION
elif page == "Ablation":
    st.title("Ablation: what do the covariates add?")
    st.markdown("<span class='muted'>Same split as the benchmark. <b>lag-only</b> uses last year’s deprivation alone; "
                "<b>covariates-only</b> removes it and keeps the 13 socioeconomic indicators.</span>", unsafe_allow_html=True)
    ab = load("ablation")
    metric = st.radio("Metric", ["MAE", "RMSE", "MASE", "R2_change"], horizontal=True)
    piv = ab.pivot_table(index="model", columns="features", values=metric)
    order = ["full (lag + 13 covariates)", "lag-only", "covariates-only (no lag)"]
    piv = piv[[c for c in order if c in piv.columns]]
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=piv.columns, y=piv.index, colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]] if metric != "R2_change" else [[0, "#0e3d7e"], [1, "#cce3fd"]],
        text=np.vectorize(lambda v: f"{v:.3f}")(piv.values), texttemplate="%{text}", xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}<br>" + metric + " %{z:.4f}<extra></extra>", colorbar=dict(thickness=10)))
    st.plotly_chart(style(fig, h=420, legend=False), use_container_width=True)
    st.caption("Darker = worse." if metric != "R2_change" else "Darker = better.")
    st.dataframe(ab[["model", "features", "target", "MAE", "RMSE", "MAE_change", "R2_change", "MASE"]].style.format(precision=4), hide_index=True)

# ================================================================== UNCERTAINTY
elif page == "Uncertainty":
    st.title("Uncertainty: conformal prediction intervals")
    st.markdown(
        "<span class='muted'>Intervals are symmetric around the point forecast and clipped to [0, 100]. "
        "<b>split</b>: calibrate once on 2018–2020. <b>normalised</b>: scale scores by each country’s recent mean |annual change|. "
        "<b>mondrian</b>: separate quantiles per deprivation tier. <b>rolling</b>: recalibrate each year on all earlier "
        "out-of-sample residuals (or the last 5 years). <b>aci</b>: adaptive conformal inference (Gibbs & Candès 2021). "
        "Panel data are not exchangeable, so we report empirical coverage, not the theorem.</span>", unsafe_allow_html=True)
    cs = load("conformal_summary")
    models = cs["model"].unique().tolist()
    m = st.selectbox("Point forecaster", models, index=models.index(proj_model) if proj_model in models else 0)
    d = cs[cs["model"] == m]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0.75, 1], y=[0.75, 1], mode="lines", line=dict(color=AXIS, dash="dot"), name="ideal", hoverinfo="skip"))
        methods = d["method"].unique().tolist()
        cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
        for i, meth in enumerate(methods):
            x = d[d["method"] == meth].sort_values("nominal")
            fig.add_trace(go.Scatter(x=x["nominal"], y=x["coverage"], mode="lines+markers", name=meth,
                                     line=dict(color=cols[i % len(cols)], width=2), marker=dict(size=8),
                                     hovertemplate=meth + "<br>target %{x:.0%} → achieved %{y:.1%}<extra></extra>"))
        fig.update_layout(xaxis_title="Nominal coverage", yaxis_title="Empirical coverage (2021–2024)",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        st.plotly_chart(style(fig, h=420), use_container_width=True)
    with c2:
        a = st.radio("Target coverage", [0.8, 0.9, 0.95], index=1, horizontal=True, format_func=lambda v: f"{v:.0%}")
        x = d[np.isclose(d["nominal"], a)].sort_values("interval_score")
        st.dataframe(x[["method", "coverage", "width", "interval_score"]].style.format(
            {"coverage": "{:.1%}", "width": "{:.2f}", "interval_score": "{:.2f}"}), hide_index=True)
        st.caption("Interval score (Gneiting & Raftery 2007) rewards narrow intervals and penalises misses; lower is better. "
                   "It is the fairest single number for comparing methods.")
        allm = cs[np.isclose(cs["nominal"], a) & (cs["method"] == x.iloc[0]["method"])].sort_values("interval_score")
        st.markdown(f"**All forecasters, {x.iloc[0]['method']} @ {a:.0%}**")
        st.dataframe(allm[["model", "coverage", "width", "interval_score"]].style.format(
            {"coverage": "{:.1%}", "width": "{:.2f}", "interval_score": "{:.2f}"}), hide_index=True)

    st.subheader("Is coverage even across groups?")
    by = st.radio("Group by", ["tier", "income_group", "year"], horizontal=True,
                  format_func={"tier": "deprivation tier", "income_group": "World Bank income group", "year": "test year"}.get)
    g = load(f"conformal_by_{by}")
    g = g[(g["model"] == m) & np.isclose(g["alpha"], round(1 - a, 2))]
    fig = go.Figure()
    for i, meth in enumerate(g["method"].unique()):
        s = g[g["method"] == meth]
        fig.add_bar(x=s[by].astype(str), y=s["coverage"], name=meth, marker_color=cols[i % len(cols)],
                    customdata=np.c_[s["width"], s["n"]],
                    hovertemplate=meth + "<br>%{x}: %{y:.1%} coverage<br>width %{customdata[0]:.2f} pp, n=%{customdata[1]}<extra></extra>")
    fig.add_hline(y=a, line=dict(color=INK, dash="dot", width=1), annotation_text=f"target {a:.0%}", annotation_font_color=INK2)
    fig.update_layout(barmode="group", yaxis_tickformat=".0%", yaxis_range=[0, 1.05], bargap=0.2, bargroupgap=0.08)
    st.plotly_chart(style(fig, h=380), use_container_width=True)

    gi = load("conformal_by_iso3")
    gi = gi[(gi["model"] == m) & np.isclose(gi["alpha"], round(1 - a, 2))]
    under = gi.groupby("method").apply(lambda s: pd.Series({
        "countries": len(s), "share fully covered": (s["coverage"] == 1).mean(),
        "share covered ≤ 50%": (s["coverage"] <= 0.5).mean()})).reset_index()
    st.markdown("**Country-level coverage** (4 test years per country): conformal guarantees are marginal, so a few countries can be missed repeatedly.")
    st.dataframe(under.style.format({"share fully covered": "{:.0%}", "share covered ≤ 50%": "{:.0%}"}), hide_index=True)

    st.subheader("Multi-horizon intervals (recursive forecasts, covariates frozen)")
    hc = load("horizon_conformal")
    hm = load("horizon_mae")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for mm in hm["model"].unique():
            s = hm[hm["model"] == mm]
            fig.add_trace(go.Scatter(x=s["h"], y=s["MAE"], name=mm, mode="lines+markers",
                                     line=dict(color=FAMILY.get(FAM.get(mm, "baseline")), width=2, dash="dot" if "(Δ)" in mm else "solid"),
                                     hovertemplate=mm + " h=%{x}: MAE %{y:.2f}<extra></extra>"))
        fig.update_layout(xaxis_title="Horizon (years ahead)", yaxis_title="MAE (pp), backtest 2009–2024", hovermode="x unified")
        st.plotly_chart(style(fig, h=380), use_container_width=True)
    with c2:
        s = hc[(hc["model"] == m) & np.isclose(hc["alpha"], round(1 - a, 2))] if m in hc["model"].unique() else hc.iloc[0:0]
        if s.empty:
            st.info(f"{m} is not in the multi-horizon set; pick a statistical or Δ model.")
        else:
            fig = go.Figure()
            for norm, col in ((False, "#f47230"), (True, "#257de0")):
                q = s[s["normalised"] == norm]
                fig.add_trace(go.Scatter(x=q["h"], y=q["coverage"], name="normalised" if norm else "absolute",
                                         mode="lines+markers", line=dict(color=col, width=2),
                                         customdata=q["width"], hovertemplate="h=%{x}: %{y:.1%}, width %{customdata:.1f} pp<extra></extra>"))
            fig.add_hline(y=a, line=dict(color=INK, dash="dot", width=1))
            fig.update_layout(xaxis_title="Horizon", yaxis_title="Coverage on 2021–2024 targets", yaxis_tickformat=".0%", yaxis_range=[0, 1.05])
            st.plotly_chart(style(fig, h=380), use_container_width=True)
            st.caption("Calibrated on forecasts whose target year ≤ 2020, evaluated on 2021–2024. Long horizons have few evaluation points.")

    if has("aci_trace"):
        st.subheader("Adaptive conformal: how the working α moves")
        tr = load("aci_trace")
        tr = tr[(tr["model"] == m) & np.isclose(tr["alpha"], round(1 - a, 2))]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tr["year"], y=tr["miscoverage"], name="realised miss rate", mode="lines+markers",
                                 line=dict(color="#f47230", width=2)))
        fig.add_trace(go.Scatter(x=tr["year"], y=tr["alpha_t"], name="working α", mode="lines+markers",
                                 line=dict(color="#257de0", width=2)))
        fig.add_hline(y=round(1 - a, 2), line=dict(color=INK2, dash="dot", width=1), annotation_text="target α")
        st.plotly_chart(style(fig, h=320), use_container_width=True)

# ================================================================== COUNTRY EXPLORER
elif page == "Country explorer":
    st.title("Country explorer")
    p = panel()
    pr = load("projections")
    names = p.drop_duplicates("iso3").set_index("iso3")["country"].sort_values()
    c1, c2 = st.columns([1, 1])
    iso = c1.selectbox("Country", names.index, format_func=lambda i: f"{names[i]} ({i})",
                       index=list(names.index).index("KEN") if "KEN" in names.index else 0)
    mlist = pr["model"].unique().tolist()
    m = c2.selectbox("Projection model", mlist, index=mlist.index(proj_model) if proj_model in mlist else 0)
    h = p[p["iso3"] == iso].sort_values("year")
    f = pr[(pr["iso3"] == iso) & (pr["model"] == m)].sort_values("year")
    last = h.dropna(subset=["deprivation"]).iloc[-1]
    f30 = f[f["year"] == 2030].iloc[0]
    a, b, c, dd = st.columns(4)
    tile(a, f"Deprivation {int(last['year'])}", f"{last['deprivation']:.1f}%", f"access {100 - last['deprivation']:.1f}%")
    tile(b, "Projected 2030", f"{f30['pred']:.1f}%", f"90% interval {f30['lo90']:.1f}–{f30['hi90']:.1f}%")
    tile(c, "People without access, 2030", f"{f30['people_pred'] / 1e6:.1f} M", f"{f30['people_lo90'] / 1e6:.1f}–{f30['people_hi90'] / 1e6:.1f} M (90%)")
    ch = h["deprivation"].diff().tail(5).mean()
    yrs_to = (last["deprivation"] / -ch) if ch < 0 else np.inf
    tile(dd, "Pace, last 5 years", f"{-ch:+.2f} pp/yr" if pd.notna(ch) else "n/a",
         f"universal access in ~{yrs_to:.0f} yrs at this pace" if np.isfinite(yrs_to) else "access not improving")

    bt = load("preds_backtest")
    bt = bt[bt["iso3"] == iso]
    fig = go.Figure()
    fx = list(f["year"])
    x0 = [int(last["year"])]
    y0 = [last["deprivation"]]
    for lvl in ("95", "90", "80"):
        fig.add_trace(go.Scatter(x=x0 + fx + fx[::-1] + x0, y=y0 + list(f[f"hi{lvl}"]) + list(f[f"lo{lvl}"])[::-1] + y0,
                                 fill="toself", fillcolor=BAND[lvl], line=dict(width=0), name=f"{lvl}% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h["year"], y=h["deprivation"], name="observed (WDI)", mode="lines+markers",
                             line=dict(color=INK, width=2), marker=dict(size=6),
                             hovertemplate="%{x}: %{y:.1f}% observed<extra></extra>"))
    if m in bt.columns:
        fig.add_trace(go.Scatter(x=bt["year"], y=bt[m], name=f"{m}: one-step backtest", mode="markers",
                                 marker=dict(size=8, color="#f47230", line=dict(color="#fff", width=2)),
                                 hovertemplate="%{x}: %{y:.1f}% forecast a year ahead<extra></extra>"))
    fig.add_trace(go.Scatter(x=x0 + fx, y=y0 + list(f["pred"]), name=f"{m}: projection", mode="lines+markers",
                             line=dict(color="#257de0", width=2, dash="dash"), marker=dict(size=7),
                             customdata=np.c_[[np.nan] + list(f["lo90"]), [np.nan] + list(f["hi90"])],
                             hovertemplate="%{x}: %{y:.1f}% (90%: %{customdata[0]:.1f}–%{customdata[1]:.1f})<extra></extra>"))
    fig.update_layout(yaxis_title="% of population without electricity", yaxis_range=[0, 100], hovermode="x unified")
    st.plotly_chart(style(fig, h=470), use_container_width=True)
    st.caption("Projection: recursive one-step forecasts with socioeconomic covariates frozen at 2024 values. Bands are "
               "horizon-specific, volatility-normalised conformal intervals calibrated on the 2008–2023 recursive backtest. "
               "This is a status-quo trajectory, not the effect of any policy.")

    st.subheader("Same country, every model in 2030")
    f2 = pr[(pr["iso3"] == iso) & (pr["year"] == 2030)].sort_values("pred")
    fig = go.Figure(go.Scatter(
        x=f2["pred"], y=f2["model"], mode="markers",
        error_x=dict(type="data", symmetric=False, array=f2["hi90"] - f2["pred"], arrayminus=f2["pred"] - f2["lo90"], color=AXIS, thickness=2, width=0),
        marker=dict(size=10, color=[FAMILY.get(FAM.get(x, "baseline")) for x in f2["model"]], line=dict(color="#fff", width=2)),
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(xaxis_title="2030 deprivation (%) with 90% interval")
    st.plotly_chart(style(fig, h=320, legend=False), use_container_width=True)

    st.subheader("Indicators")
    show = st.multiselect("Indicators", [c for c in h.columns if c not in ("iso3", "country", "income_group", "year")],
                          default=["water", "internet", "rural_share"])
    for v in show:
        fig = go.Figure(go.Scatter(x=h["year"], y=h[v], mode="lines+markers", line=dict(color="#257de0", width=2), marker=dict(size=5),
                                   hovertemplate="%{x}: %{y:,.2f}<extra></extra>"))
        fig.update_layout(title=dict(text=v, font=dict(size=13, color=INK2)))
        st.plotly_chart(style(fig, h=200, legend=False), use_container_width=True)

# ================================================================== 2030 OUTLOOK
elif page == "2030 outlook":
    st.title("2030 outlook under a status-quo assumption")
    pr = load("projections")
    agg = load("projection_aggregates")
    hist = load("history_aggregates")
    mlist = pr["model"].unique().tolist()
    m = st.selectbox("Projection model", mlist, index=mlist.index(proj_model) if proj_model in mlist else 0)
    st.markdown(f"<div class='warnbox'>SDG 7.1 targets universal access by 2030. These projections freeze socioeconomic "
                f"covariates at their last observed values and propagate {m}’s own forecasts forward. They describe where "
                "current momentum leads, not what policy could achieve.</div>", unsafe_allow_html=True)
    metric = st.radio("Regional measure", ["people_without_m", "pop_weighted", "unweighted_mean"], horizontal=True,
                      format_func={"people_without_m": "People without electricity (millions)",
                                   "pop_weighted": "Population-weighted %", "unweighted_mean": "Unweighted country mean %"}.get)
    a = agg[agg["model"] == m]
    fig = go.Figure()
    if metric == "people_without_m":
        fig.add_trace(go.Scatter(x=list(a["year"]) + list(a["year"])[::-1], y=list(a["people_hi90_m"]) + list(a["people_lo90_m"])[::-1],
                                 fill="toself", fillcolor=BAND["90"], line=dict(width=0), name="90% envelope (all countries at their bounds)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist["year"], y=hist[metric], name="observed", mode="lines+markers", line=dict(color=INK, width=2), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=a["year"], y=a[metric], name=f"{m} projection", mode="lines+markers", line=dict(color="#257de0", width=2, dash="dash"), marker=dict(size=7)))
    fig.update_layout(hovermode="x unified", yaxis_title=metric.replace("_m", " (millions)").replace("_", " "))
    st.plotly_chart(style(fig, h=400), use_container_width=True)
    st.caption("Population is extrapolated at each country’s mean growth rate over 2020–2024. The regional people-count "
               "envelope sums country bounds, so it is conservative (wider than a joint 90% interval).")

    st.subheader("Countries ranked by projected 2030 deprivation")
    rank_by = st.radio("Rank by", ["pred", "people_pred"], horizontal=True,
                       format_func={"pred": "% of population", "people_pred": "number of people"}.get)
    f = pr[(pr["model"] == m) & (pr["year"] == 2030)].sort_values(rank_by, ascending=True)
    if rank_by == "pred":
        x, lo, hi, lab = f["pred"], f["lo90"], f["hi90"], "% without electricity, 2030 (90% interval)"
    else:
        x, lo, hi, lab = f["people_pred"] / 1e6, f["people_lo90"] / 1e6, f["people_hi90"] / 1e6, "People without electricity, 2030, millions (90% interval)"
    fig = go.Figure(go.Scatter(
        x=x, y=f["country"], mode="markers",
        error_x=dict(type="data", symmetric=False, array=hi - x, arrayminus=x - lo, color=AXIS, thickness=2, width=0),
        marker=dict(size=8, color="#257de0", line=dict(color="#fff", width=1.5)),
        customdata=np.c_[lo, hi, f["income_group"]],
        hovertemplate="<b>%{y}</b><br>%{x:.1f} (%{customdata[0]:.1f}–%{customdata[1]:.1f})<br>%{customdata[2]}<extra></extra>"))
    fig.update_layout(xaxis_title=lab)
    st.plotly_chart(style(fig, h=1000, legend=False), use_container_width=True)
    st.download_button("Download projections (CSV)", pr.to_csv(index=False), "safe_africa_projections.csv")

# ================================================================== EXPLAINABILITY
elif page == "Explainability":
    st.title("What drives the forecasts?")
    st.markdown("<span class='muted'>Attributions describe the fitted model, not causal effects. TreeSHAP is exact for tree ensembles; "
                "Ridge coefficients are on standardised inputs, so their magnitudes are comparable.</span>", unsafe_allow_html=True)
    ex = load("explainability")
    for m in ex["model"].unique():
        e = ex[ex["model"] == m].copy()
        e["abs"] = e["importance"].abs()
        e = e.sort_values("abs").tail(10)
        method = e["method"].iloc[0]
        signed = "coefficient" in method
        fig = go.Figure(go.Bar(
            x=e["importance"], y=e["feature"].str.replace("lag_", ""), orientation="h",
            marker_color=np.where(e["importance"] >= 0, "#257de0", "#ec4647") if signed else "#257de0",
            hovertemplate="%{y}: %{x:.4f}<extra></extra>", text=[f"{v:.3f}" for v in e["importance"]], textposition="outside",
            textfont=dict(color=INK2, size=11)))
        fig.update_layout(title=dict(text=f"{m} — {method}", font=dict(size=14)), bargap=0.3)
        st.plotly_chart(style(fig, h=360, legend=False), use_container_width=True)
        if signed and "Δ" in m:
            st.caption("For the change model, a positive coefficient means the variable is associated with deprivation "
                       "*rising* (slower progress) next year; negative means faster progress.")
    if has("shap_xgb_test"):
        st.subheader("TreeSHAP by country (XGBoost, test years)")
        sh = load("shap_xgb_test")
        iso = st.selectbox("Country", sorted(sh["iso3"].unique()))
        s = sh[sh["iso3"] == iso].drop(columns=["iso3", "year"]).mean().sort_values()
        s = s[s.abs() > 1e-6].tail(8)
        fig = go.Figure(go.Bar(x=s.values, y=s.index.str.replace("lag_", ""), orientation="h",
                               marker_color=np.where(s.values >= 0, "#257de0", "#ec4647")))
        fig.update_layout(xaxis_title="mean SHAP (pp of deprivation)")
        st.plotly_chart(style(fig, h=320, legend=False), use_container_width=True)

# ================================================================== EQUITY
elif page == "Equity audit":
    st.title("Equity audit: who does the forecaster fail?")
    st.markdown("<span class='muted'>Official World Bank income groups replace the draft’s median-GDP split. Group gaps are tested "
                "with a country-block bootstrap.</span>", unsafe_allow_html=True)
    eq = load("equity")
    m = st.selectbox("Model", MAIN["model"].tolist(), index=0)
    gap = S.get("equity_gap_low_income", {})
    if gap:
        st.markdown(f"<div class='finding'>For <b>{gap['model']}</b>, MAE in low-income countries minus all others: "
                    f"<b>{gap['gap']:+.3f} pp</b>, 95% CI [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}] "
                    f"({gap['n_low']} low-income vs {gap['n_other']} other countries).</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    for col, by, title in ((c1, "income_group", "By World Bank income group"), (c2, "tier", "By deprivation tier (lagged)")):
        e = eq[(eq["by"] == by) & (eq["model"] == m)]
        fig = go.Figure()
        fig.add_bar(x=e["group"], y=e["MAE"], name="MAE", marker_color="#257de0", customdata=e["n"],
                    hovertemplate="%{x}<br>MAE %{y:.3f}, n=%{customdata}<extra></extra>")
        fig.add_bar(x=e["group"], y=e["Bias"], name="Bias (pred − actual)", marker_color="#f47230",
                    hovertemplate="%{x}<br>bias %{y:+.3f}<extra></extra>")
        fig.update_layout(title=dict(text=title, font=dict(size=14)), barmode="group", bargap=0.3, yaxis_title="pp")
        col.plotly_chart(style(fig, h=360), use_container_width=True)
    e = eq[(eq["by"] == "iso3") & (eq["model"] == m)]
    fig = go.Figure(go.Choropleth(
        locations=e["group"], z=e["MAE"], colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]], marker_line_color="#fff", marker_line_width=0.6,
        colorbar=dict(title="MAE (pp)", thickness=10), customdata=np.c_[e["Bias"]],
        hovertemplate="<b>%{location}</b><br>MAE %{z:.2f}<br>bias %{customdata[0]:+.2f}<extra></extra>"))
    fig.update_geos(scope="africa", showframe=False, showcoastlines=False, lataxis_range=[-36, 26], lonaxis_range=[-20, 55],
                    landcolor="#f3f3f3", showland=True)
    st.subheader("Country-level error (2021–2024)")
    st.plotly_chart(style(fig, h=480, legend=False), use_container_width=True)
    st.dataframe(e.sort_values("MAE", ascending=False)[["group", "MAE", "Bias", "n"]].rename(columns={"group": "iso3"})
                 .style.format(precision=3), hide_index=True)
    if has("holdout_results"):
        st.subheader("Generalisation to unseen countries (leave-countries-out, 6 folds)")
        st.dataframe(load("holdout_results")[["model", "MAE", "RMSE", "MAE_change", "MASE"]].style.format(precision=4), hide_index=True)

# ================================================================== DATA & METHODS
elif page == "Data & methods":
    st.title("Data, methods and reproducibility")
    D = S.get("data", {})
    c1, c2, c3, c4 = st.columns(4)
    tile(c1, "Economies", D.get("n_countries"), "World Bank SSF region")
    tile(c2, "Panel rows", D.get("panel_rows"), "2000–2024")
    tile(c3, "Observed target", D.get("observed_target"), f"mean {D.get('target_mean')}%, sd {D.get('target_sd')}")
    tile(c4, "Supervised rows", D.get("supervised_rows"), " / ".join(f"{k} {v}" for k, v in D.get("split_rows", {}).items()))
    st.subheader("Missingness")
    miss = pd.Series(D.get("missingness", {})).sort_values()
    fig = go.Figure(go.Bar(x=miss.values, y=miss.index, orientation="h",
                           marker_color=np.where(miss.values > 0.7, CRIT, "#257de0"),
                           text=[f"{v:.1%}" for v in miss.values], textposition="outside", textfont=dict(color=INK2, size=11)))
    fig.add_vline(x=0.7, line=dict(color=INK2, dash="dot", width=1), annotation_text="70% exclusion rule")
    fig.update_layout(xaxis_tickformat=".0%")
    st.plotly_chart(style(fig, h=420, legend=False), use_container_width=True)
    st.subheader("Tuned hyperparameters (expanding-window CV)")
    st.json(S.get("params", {}), expanded=False)
    st.subheader("Reproduce")
    st.code("pip install -r requirements.txt\npython scripts/run_all.py          # full pipeline -> results/\nstreamlit run app/app.py           # this app", language="bash")
    st.subheader("Ethics and limitations")
    st.markdown(
        "- **Measurement.** WDI access rates are partly model-based between survey years (World Bank Global Electrification "
        "Database). Smooth interpolated series flatter persistence and trend models.\n"
        "- **Scale.** National rates hide rural/urban and sub-national gaps; the forecasts cannot identify which communities to electrify.\n"
        "- **Meaning of access.** The indicator records a connection, not reliability, affordability or tier of service.\n"
        "- **Projections are conditional** on frozen covariates and are not policy effects. Using them to *de*-prioritise a "
        "country whose trajectory looks good would be a misuse.\n"
        "- **Intervals** are marginal: coverage is not guaranteed for every country, and the exchangeability assumption is violated by panel dependence.\n"
        "- **Fairness.** Errors are reported by income group, deprivation tier and country so that systematic under-performance for the "
        "most deprived places is visible rather than averaged away.")
