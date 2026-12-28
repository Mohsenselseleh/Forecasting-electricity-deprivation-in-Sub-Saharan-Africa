"""Paper figures (PDF + PNG) and LaTeX tables from results/.

    python scripts/make_paper_assets.py

Writes results/figures/*.pdf|png and results/tables/*.tex, sized for the
two-column IJCAI template (\\columnwidth = 3.3in, \\textwidth = 7in).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
TAB = os.path.join(RES, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666", "#e7e7e7"
FAMILY = {"baseline": GRAY, "statistical": BLUE, "ml": ORANGE, "neural": AQUA}
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})
r = lambda n: pd.read_csv(os.path.join(RES, f"{n}.csv"))  # noqa: E731
S = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("figure", name)


def tex(df: pd.DataFrame, name: str, caption: str, label: str, fmt=None, bold_min=None):
    fmt = fmt or {}
    d = df.copy()
    for c in d.columns:
        if c in fmt:
            vals = d[c]
            s = vals.map(lambda v: fmt[c].format(v) if pd.notna(v) else "--")
            if bold_min and c in bold_min:
                best = vals.min() if bold_min[c] == "min" else vals.max()
                s = np.where(vals == best, "\\textbf{" + s + "}", s)
            d[c] = s
    cols = "l" + "r" * (len(d.columns) - 1)
    body = " \\\\\n".join(" & ".join(str(x) for x in row) for row in d.astype(str).to_numpy())
    head = " & ".join(d.columns)
    out = (f"\\begin{{table}}[t]\n\\centering\\small\n\\caption{{{caption}}}\\label{{{label}}}\n"
           f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    out = out.replace("Δ", "$\\Delta$").replace("%", "\\%").replace("R2", "$R^2$")
    open(os.path.join(TAB, f"{name}.tex"), "w", encoding="utf-8").write(out)
    print("table ", name)


main = r("main_results")
mae = main.set_index("model")["MAE"]

# ---------------------------------------------------------------- Figure 1: level vs change target
pairs = [m for m in ["Ridge", "Random Forest", "XGBoost", "LightGBM", "MLP", "LSTM"] if f"{m} (Δ)" in mae]
fig, ax = plt.subplots(figsize=(3.3, 2.1))
for i, m in enumerate(pairs):
    ax.plot([mae[m], mae[f"{m} (Δ)"]], [i, i], color="#c2c2c2", lw=1.5, zorder=1)
ax.scatter([mae[m] for m in pairs], range(len(pairs)), s=28, color=ORANGE, label="level target", zorder=2, edgecolor="white", lw=1)
ax.scatter([mae[f"{m} (Δ)"] for m in pairs], range(len(pairs)), s=28, color=BLUE, label="change target (Δ)", zorder=3, edgecolor="white", lw=1)
for ref, lab, ls in ((mae["Persistence"], "Persistence", ":"), (mae["Drift"], "Drift", "--"), (mae["AR(1)"], "AR(1)", "-.")):
    ax.axvline(ref, color=INK2, lw=0.8, ls=ls, label=f"{lab} ({ref:.2f})")
ax.set_yticks(range(len(pairs)), pairs)
ax.invert_yaxis()
ax.set_xlabel("Test MAE, 2021–2024 (pp)")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=6, columnspacing=0.8, handlelength=1.6)
save(fig, "fig1_level_vs_change")

# ---------------------------------------------------------------- Figure 2: calibration
cs = r("conformal_summary")
pm = S["projection_model"]
hc = r("horizon_conformal")
fig, axes = plt.subplots(1, 2, figsize=(7, 2.3))
ax = axes[0]
d = cs[cs["model"] == pm]
methods = ["split", "split-normalised", "mondrian-normalised", "rolling-normalised", "aci-normalised"]
cols = [GRAY, ORANGE, AQUA, BLUE, "#6a4ce2"]
ax.plot([0.78, 0.97], [0.78, 0.97], color=INK2, lw=0.8, ls=":")
for meth, c in zip(methods, cols):
    x = d[d["method"] == meth].sort_values("nominal")
    ax.plot(x["nominal"], x["coverage"], marker="o", ms=3.5, lw=1.4, color=c, label=meth)
ax.set_xlabel("Nominal coverage")
ax.set_ylabel("Empirical coverage, 2021–2024")
ax.set_title(f"(a) One-step intervals, {pm}")
ax.legend(frameon=False, fontsize=6)
ax = axes[1]
x = hc[(hc["model"] == pm) & np.isclose(hc["alpha"], 0.10)]
for norm, c, lab, dy in ((False, ORANGE, "absolute scores", 7), (True, BLUE, "volatility-normalised", -10)):
    q = x[x["normalised"] == norm]
    ax.plot(q["h"], q["coverage"], marker="o", ms=3.5, lw=1.4, color=c, label=lab)
    for h_, cov, w in zip(q["h"], q["coverage"], q["width"]):  # width as direct labels: one axis only
        ax.annotate(f"{w:.0f}", (h_, cov), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6, color=c)
ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
ax.set_ylim(0.75, 1.02)
ax.set_xlabel("Forecast horizon (years)")
ax.set_ylabel("Coverage of 90% interval")
ax.set_title("(b) Recursive multi-step, 90% target (labels: width, pp)")
ax.legend(frameon=False, fontsize=6, loc="lower left")
fig.tight_layout()
save(fig, "fig2_calibration")

# ---------------------------------------------------------------- Figure 3: 2030 outlook
agg, hist, pr = r("projection_aggregates"), r("history_aggregates"), r("projections")
a = agg[agg["model"] == pm]
fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
ax.plot(hist["year"], hist["people_without_m"], color=INK, lw=1.5, marker="o", ms=2.5, label="observed (WDI)")
ax.fill_between(a["year"], a["people_lo90_m"], a["people_hi90_m"], color=BLUE, alpha=0.18, lw=0, label="90% envelope")
ax.plot(a["year"], a["people_without_m"], color=BLUE, lw=1.5, ls="--", marker="o", ms=2.5, label=f"{pm} projection")
ax.set_ylabel("People without electricity (millions)")
ax.set_title("(a) 48 SSA economies")
ax.legend(frameon=False, loc="lower left")
ax = axes[1]
f = pr[(pr["model"] == pm) & (pr["year"] == 2030)].sort_values("people_pred", ascending=False).head(12)[::-1]
y = np.arange(len(f))
ax.errorbar(f["people_pred"] / 1e6, y, xerr=[(f["people_pred"] - f["people_lo90"]) / 1e6, (f["people_hi90"] - f["people_pred"]) / 1e6],
            fmt="o", ms=3.5, color=BLUE, ecolor="#9dc8f7", elinewidth=2, capsize=0)
ax.set_yticks(y, [f"{c} ({p:.0f}%)" for c, p in zip(f["country"], f["pred"])])
ax.set_xlabel("People without electricity in 2030 (millions, 90% interval)")
ax.set_title("(b) Largest projected deficits (projected % in brackets)")
fig.tight_layout()
save(fig, "fig3_outlook_2030")

# ---------------------------------------------------------------- tables
t = main[["model", "MAE", "RMSE", "R2", "MAE_change", "R2_change", "MASE"]].rename(
    columns={"MAE_change": "MAE(Δ)", "R2_change": "R2(Δ)", "model": "Model"})
tex(t, "tab_main", "One-step-ahead test performance, 2021--2024 (192 matched country-years). $\\Delta$ models learn the annual change. "
    "R2($\\Delta$) is relative to the zero-change forecast; MASE scales errors by each country's in-sample mean absolute change.",
    "tab:main", fmt={c: "{:.3f}" for c in t.columns if c != "Model"},
    bold_min={"MAE": "min", "RMSE": "min", "MAE(Δ)": "min", "MASE": "min", "R2": "max", "R2(Δ)": "max"})

sig = r("significance")
k = sig[(sig["a"] == "AR(1)") & (sig["b"] == "Ridge")][["sample", "loss", "diff", "ci_lo", "ci_hi", "p_boot", "p_wilcoxon"]].copy()
k["95% CI"] = k.apply(lambda x: f"[{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}]", axis=1)
k = k[["sample", "loss", "diff", "95% CI", "p_boot", "p_wilcoxon"]].rename(columns={"diff": "AR(1)$-$Ridge", "p_boot": "$p$ (boot)", "p_wilcoxon": "$p$ (Wilcoxon)"})
tex(k, "tab_ar1_ridge", "AR(1) vs Ridge: difference in mean loss with 95\\% country-block bootstrap CI (5{,}000 draws).",
    "tab:sig", fmt={"AR(1)$-$Ridge": "{:+.4f}", "$p$ (boot)": "{:.3f}", "$p$ (Wilcoxon)": "{:.3f}"})

c = cs[np.isclose(cs["alpha"], 0.10) & cs["model"].isin([pm, "AR(1)", "Ridge", "Drift", "Persistence"])]
c = c.pivot_table(index="method", columns="model", values=["coverage", "width"])
c.columns = [f"{m} {v}" for v, m in c.columns]
c = c.reset_index()
tex(c, "tab_conformal", "Empirical coverage and mean width (pp) of nominal 90\\% intervals, 2021--2024.", "tab:conf",
    fmt={col: ("{:.3f}" if "coverage" in col else "{:.2f}") for col in c.columns if col != "method"})

ab = r("ablation").pivot_table(index="model", columns="features", values="MAE").reset_index()
tex(ab, "tab_ablation", "Feature ablation, test MAE (pp).", "tab:abl", fmt={col: "{:.3f}" for col in ab.columns if col != "model"})
print("done")
