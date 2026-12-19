"""Drift and concentration: how much 'patrol last year's hotspots' leaves on the table.

Usage in a notebook (after clean_asam):
    from drift import drift_table, drift_summary, plot_drift
    CHOICES = {"Malacca-Singapore": 0.25, "Gulf of Guinea": 1.0, "Aden-Somali": 2.0}
    dt = drift_table(attacks, CHOICES, k=3)
    drift_summary(dt)
    plot_drift(dt, "F0_hotspot_drift.png")

All measures are yearly and use reported attacks with full information, so they describe
the data, not bandit performance.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from zones import assign_zone

FEW = 20  # years with fewer attacks than this are flagged as noisy


def _top_k(counts, k):
    """K busiest zones; ties broken by zone id so the result is reproducible."""
    c = counts[counts > 0]
    return set(c.sort_index().sort_values(ascending=False, kind="stable").index[:k])


def drift_table(attacks, choices, k=3):
    rows = []
    for region, deg in choices.items():
        sub = assign_zone(attacks, region, deg)
        sub["year"] = sub["dateofocc"].dt.year
        counts = sub.groupby(["year", "zone"]).size().unstack(fill_value=0)  # year x zone
        years = counts.index.tolist()
        for prev, year in zip(years[:-1], years[1:]):
            now, last = counts.loc[year], counts.loc[prev]
            n = now.sum()
            top_now, top_last = _top_k(now, k), _top_k(last, k)
            in_top_now = now[list(top_now)].sum()       # best K zones in hindsight
            in_top_last = now[list(top_last)].sum()     # what last year's hotspots caught
            both = (now + last) > 0                     # zones active in either year
            rho = spearmanr(last[both], now[both])[0] if both.sum() > 2 else np.nan
            rows.append({
                "region": region, "year": year, "attacks": int(n),
                "concentration": in_top_now / n if n else np.nan,
                "hotspot_share": in_top_last / n if n else np.nan,
                "hotspot_score": in_top_last / in_top_now if in_top_now else np.nan,
                "topk_overlap": len(top_now & top_last) / k,
                "spearman": rho,
                "few_attacks": n < FEW,
            })
    return pd.DataFrame(rows)


def drift_summary(dt):
    """One row per region: attack-weighted averages over years with enough attacks."""
    ok = dt[~dt["few_attacks"]]
    def wavg(g, col):
        return np.average(g[col], weights=g["attacks"])
    out = ok.groupby("region").apply(lambda g: pd.Series({
        "years used": len(g),
        "concentration (top-K share)": wavg(g, "concentration"),
        "hotspot share (last year's top-K)": wavg(g, "hotspot_share"),
        "hotspot score": wavg(g, "hotspot_score"),
        "drift gap (1 - score)": 1 - wavg(g, "hotspot_score"),
        "top-K overlap": g["topk_overlap"].mean(),
        "Spearman, year to year": g["spearman"].mean(),
    }), include_groups=False)
    return out.round(2)


def plot_drift(dt, path=None, k=3):
    """Small multiples, one panel per region: share of each year's attacks in that year's
    top-K zones (hindsight ceiling) vs in last year's top-K zones (hotspot rule)."""
    import matplotlib.pyplot as plt

    blue, orange = "#257de0", "#f47230"
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    regions = list(dt["region"].unique())
    fig, axes = plt.subplots(1, len(regions), figsize=(5 * len(regions), 3.8), sharey=True)
    for ax, region in zip(np.atleast_1d(axes), regions):
        d = dt[dt["region"] == region]
        ax.fill_between(d["year"], d["hotspot_share"], d["concentration"],
                        color=orange, alpha=0.12, linewidth=0)
        for col, colour, label in [("concentration", blue, f"Best {k} zones in hindsight"),
                                   ("hotspot_share", orange, f"Last year's top {k} zones")]:
            ax.plot(d["year"], d[col], color=colour, linewidth=2, label=label)
            solid, faint = d[~d["few_attacks"]], d[d["few_attacks"]]
            ax.plot(solid["year"], solid[col], "o", color=colour, markersize=5)
            ax.plot(faint["year"], faint[col], "o", markersize=5,
                    markerfacecolor="white", markeredgecolor=colour)
        ax.set_title(region, loc="left", fontsize=11, color=ink)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks(d["year"][::2])
        ax.tick_params(colors=ink2, labelsize=8)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cccccc")
    np.atleast_1d(axes)[0].set_ylabel("Share of the year's attacks", color=ink2)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("How much of each year's attacks the hotspot rule catches", x=0.01,
                 ha="left", fontsize=12, color=ink)
    fig.text(0.01, -0.03,
             f"Shaded gap = attacks lost to drift. Hollow markers: fewer than {FEW} attacks that year. "
             "Reported attacks, full information; 2024 to 25 June. Source: NGA ASAM.",
             fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def noise_benchmark(attacks, choices, k=3, sims=500, seed=4200):
    """Hotspot score expected with NO drift: each zone keeps its 2010-24 share of attacks
    every year, and yearly counts are Poisson around it. Even then last year's top K
    trails this year's, because this year's top K is picked after seeing the noise.
    Observed scores well below this benchmark mean real drift, not just noise."""
    rng = np.random.default_rng(seed)
    out = {}
    for region, deg in choices.items():
        sub = assign_zone(attacks, region, deg)
        sub["year"] = sub["dateofocc"].dt.year
        counts = sub.groupby(["year", "zone"]).size().unstack(fill_value=0)
        share, totals = counts.sum() / counts.values.sum(), counts.sum(axis=1)
        scores = []
        for _ in range(sims):
            sim = pd.DataFrame(rng.poisson(np.outer(totals, share)),
                               index=counts.index, columns=counts.columns)
            num = den = 0.0
            for prev, year in zip(sim.index[:-1], sim.index[1:]):
                if totals[year] < FEW:
                    continue
                now = sim.loc[year]
                best = now[list(_top_k(now, k))].sum()
                if best:
                    num += totals[year] * now[list(_top_k(sim.loc[prev], k))].sum() / best
                    den += totals[year]
            scores.append(num / den)
        out[region] = {"no-drift score": np.mean(scores),
                       "no-drift 5th pct": np.percentile(scores, 5),
                       "no-drift 95th pct": np.percentile(scores, 95)}
    return pd.DataFrame(out).T.round(2)
