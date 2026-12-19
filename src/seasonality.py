"""Trend and seasonality of attacks per region.

Usage in a notebook (after clean_asam):
    from seasonality import monthly_counts, plot_annual, seasonal_index, plot_seasonal, season_tests
    mc = monthly_counts(attacks)
    plot_annual(mc, "A8_annual_attacks.png")
    plot_seasonal(seasonal_index(mc), "A9_seasonal_profile.png")
    season_tests(mc)
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2

from asam_regions import REGIONS

START, END = "2010-01", "2024-06"     # ASAM stops on 25 June 2024
FEW = 20                              # years with fewer attacks are left out of the seasonal index
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Malacca/Singapore monsoon seasons (check against a meteorological source before citing):
# northeast monsoon Dec-Mar, southwest monsoon Jun-Sep, inter-monsoon Apr-May and Oct-Nov.
MALACCA_SEASON = {12: "NE monsoon", 1: "NE monsoon", 2: "NE monsoon", 3: "NE monsoon",
                  6: "SW monsoon", 7: "SW monsoon", 8: "SW monsoon", 9: "SW monsoon",
                  4: "Inter-monsoon", 5: "Inter-monsoon", 10: "Inter-monsoon", 11: "Inter-monsoon"}


# Somali Basin / Gulf of Aden: the southwest monsoon (Jun-Sep) brings rough seas that limit
# small skiffs. A standard expectation in the piracy literature; check before citing.
ADEN_SEASON = {m: ("SW monsoon" if m in (6, 7, 8, 9) else "Rest of year") for m in range(1, 13)}

SEASON_TESTS = {  # region: (season map, reference level)
    "Malacca-Singapore": (MALACCA_SEASON, "Inter-monsoon"),
    "Aden-Somali": (ADEN_SEASON, "Rest of year"),
}


def monthly_counts(attacks):
    """Attacks per region per month, zeros included."""
    periods = pd.period_range(START, END, freq="M")
    out = []
    for region in REGIONS:
        sub = attacks[attacks["region"] == region]
        c = sub["dateofocc"].dt.to_period("M").value_counts().reindex(periods, fill_value=0)
        out.append(pd.DataFrame({"region": region, "period": periods, "attacks": c.values}))
    mc = pd.concat(out, ignore_index=True)
    mc["year"] = mc["period"].dt.year
    mc["month"] = mc["period"].dt.month
    return mc


def seasonal_index(mc):
    """For each region and calendar month: attacks that month divided by that year's monthly
    average, averaged over years. 1 = an average month. Dividing by each year's own average
    removes the trend, so a big year does not dominate."""
    full = mc[mc["year"] < 2024]                       # 2024 has only six months
    annual = full.groupby(["region", "year"])["attacks"].transform("sum")
    full = full[annual >= FEW].copy()
    full["ratio"] = full["attacks"] / (full.groupby(["region", "year"])["attacks"].transform("mean"))
    g = full.groupby(["region", "month"])["ratio"]
    idx = pd.DataFrame({"index": g.mean(), "se": g.std() / np.sqrt(g.count()),
                        "years": g.count()}).reset_index()
    return idx


def _lr_test(df, formula_full, formula_null):
    full = smf.negativebinomial(formula_full, df).fit(disp=0, maxiter=200)
    null = smf.negativebinomial(formula_null, df).fit(disp=0, maxiter=200)
    stat = 2 * (full.llf - null.llf)
    dof = full.df_model - null.df_model
    return stat, dof, chi2.sf(stat, dof), full


def season_tests(mc):
    """Negative binomial regressions of monthly counts, with year fixed effects to absorb
    the trend. Likelihood-ratio tests ask whether month (or monsoon season) adds anything."""
    rows = []
    for region in REGIONS:
        df = mc[mc["region"] == region].copy()
        df["year"] = df["year"].astype(str)
        stat, dof, p, _ = _lr_test(df, "attacks ~ C(year) + C(month)", "attacks ~ C(year)")
        rows.append({"region": region, "test": "12 calendar months",
                     "LR stat": stat, "df": dof, "p-value": p})
        if region in SEASON_TESTS:
            season_map, ref = SEASON_TESTS[region]
            df["season"] = df["month"].map(season_map)
            stat, dof, p, fit = _lr_test(
                df, f"attacks ~ C(year) + C(season, Treatment('{ref}'))", "attacks ~ C(year)")
            rows.append({"region": region, "test": f"season ({df['season'].nunique()} levels)",
                         "LR stat": stat, "df": dof, "p-value": p})
            for name, coef in fit.params.items():
                if "season" in name:
                    level = name.split("[T.")[1].rstrip("]")
                    rows.append({"region": region, "test": f"  {level} vs {ref.lower()}",
                                 "rate ratio": np.exp(coef), "p-value": fit.pvalues[name]})
    cols = ["region", "test", "LR stat", "df", "rate ratio", "p-value"]
    return pd.DataFrame(rows).reindex(columns=cols).round(3)


def _style(ax, ink2="#666666"):
    ax.tick_params(colors=ink2, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#cccccc")


def plot_annual(mc, path=None):
    """Attacks per year, one panel per region (own y-scale: totals differ several-fold)."""
    import matplotlib.pyplot as plt
    ink, ink2, blue = "#191919", "#666666", "#257de0"
    yearly = mc.groupby(["region", "year"])["attacks"].sum()
    fig, axes = plt.subplots(1, len(REGIONS), figsize=(15, 3.6))
    for ax, region in zip(axes, REGIONS):
        y = yearly.loc[region]
        ax.plot(y.index, y.values, color=blue, linewidth=2, marker="o", markersize=4)
        ax.plot(2024, y[2024], "o", markersize=6, markerfacecolor="white", markeredgecolor=blue)
        ax.set_title(region, loc="left", fontsize=11, color=ink)
        ax.set_xticks(y.index[::2])
        ax.set_ylim(0, None)
        _style(ax)
    axes[0].set_ylabel("Attacks per year", color=ink2)
    fig.suptitle("Attacks per year by region", x=0.01, ha="left", fontsize=12, color=ink)
    fig.text(0.01, -0.03, "Hollow marker: 2024 runs to 25 June only. Each panel has its own scale. "
             "Source: NGA ASAM, cleaned piracy/robbery and kidnapping/hijacking.",
             fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def plot_seasonal(idx, path=None):
    """Seasonal index by calendar month, one panel per region, with +/- 1 standard error."""
    import matplotlib.pyplot as plt
    ink, ink2, blue = "#191919", "#666666", "#257de0"
    fig, axes = plt.subplots(1, len(REGIONS), figsize=(15, 3.6), sharey=True)
    for ax, region in zip(axes, REGIONS):
        d = idx[idx["region"] == region].sort_values("month")
        ax.bar(d["month"], d["index"], width=0.7, color=blue, edgecolor="white", linewidth=2)
        ax.errorbar(d["month"], d["index"], yerr=d["se"], fmt="none", ecolor=ink2,
                    elinewidth=1, capsize=0)
        ax.axhline(1, color=ink2, linewidth=1, linestyle=(0, (4, 3)))
        n_years = int(d["years"].max()) if len(d) else 0
        ax.set_title(f"{region} ({n_years} years)", loc="left", fontsize=11, color=ink)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels([m[0] for m in MONTHS])
        _style(ax)
    axes[0].set_ylabel("Attacks relative to\nthat year's average month", color=ink2)
    fig.suptitle("Seasonal profile of attacks", x=0.01, ha="left", fontsize=12, color=ink)
    fig.text(0.01, -0.03, f"1.0 (dashed) = an average month. Bars: mean over years with at least {FEW} "
             "attacks, 2010-23; lines: ±1 standard error. Source: NGA ASAM.",
             fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig
