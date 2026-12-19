"""Zone grids, zone-period count panels and sparsity diagnostics.

Usage in a notebook (after clean_asam):
    from zones import sparsity_table, coverage_table, build_panel, plot_zones
    attacks = events[events["is_attack"]]
    sparsity_table(attacks, SCHEMES)                      # compare grids x periods
    panel = build_panel(attacks, "Malacca-Singapore", 0.25, "M")   # zone x month counts
"""
import numpy as np
import pandas as pd

from asam_regions import REGIONS

START, END = "2010-01-01", "2024-06-30"   # ASAM stops on 25 June 2024
MIN_EVENTS = 5                            # a zone needs >= 5 attacks in 2010-24 to be a patrol option

# Grids to compare, chosen from the spread of attacks in each region
SCHEMES = {
    "Malacca-Singapore": [0.25, 0.5],
    "Gulf of Guinea": [0.5, 1.0],
    "Aden-Somali": [1.0, 2.0],
}


def assign_zone(attacks, region, deg):
    """Grid-cell id for each attack, counted from the region box's south-west corner."""
    _, lat0, _, lon0, _ = REGIONS[region]
    sub = attacks[attacks["region"] == region].copy()
    sub["row"] = np.floor((sub["lat"] - lat0) / deg).astype(int)
    sub["col"] = np.floor((sub["lon"] - lon0) / deg).astype(int)
    sub["zone"] = sub["row"].astype(str) + "_" + sub["col"].astype(str)
    return sub


def zone_centres(zones, region, deg):
    """(lat, lon) of each cell's centre, for maps and for covariates such as distance to port."""
    _, lat0, _, lon0, _ = REGIONS[region]
    rc = pd.Series(zones).str.split("_", expand=True).astype(int)
    return pd.DataFrame({"zone": zones,
                         "lat": lat0 + (rc[0].to_numpy() + 0.5) * deg,
                         "lon": lon0 + (rc[1].to_numpy() + 0.5) * deg})


def arm_zones(sub, min_events=MIN_EVENTS):
    counts = sub["zone"].value_counts()
    return counts[counts >= min_events].index.tolist()


def build_panel(attacks, region, deg, freq="M", min_events=MIN_EVENTS):
    """Zone x period counts for the patrol zones, zeros included.
    freq: "M" for months, "W" for weeks."""
    sub = assign_zone(attacks, region, deg)
    zones = arm_zones(sub, min_events)
    periods = pd.period_range(START, END, freq=freq)
    sub["period"] = sub["dateofocc"].dt.to_period(freq)
    counts = (sub[sub["zone"].isin(zones)]
              .groupby(["zone", "period"]).size())
    full = pd.MultiIndex.from_product([zones, periods], names=["zone", "period"])
    return counts.reindex(full, fill_value=0).rename("attacks").reset_index()


def sparsity_table(attacks, schemes=SCHEMES, min_events=MIN_EVENTS):
    rows = []
    for region, degs in schemes.items():
        for deg in degs:
            sub = assign_zone(attacks, region, deg)
            zones = arm_zones(sub, min_events)
            covered = sub["zone"].isin(zones).mean()
            for freq, label in [("W", "week"), ("M", "month")]:
                panel = build_panel(attacks, region, deg, freq, min_events)
                y = panel["attacks"]
                per_zone = panel.groupby("zone")["attacks"].mean().sort_values(ascending=False)
                rows.append({
                    "region": region, "grid": f"{deg}°", "period": label,
                    "zones with any attack": sub["zone"].nunique(),
                    f"patrol zones (>= {min_events})": len(zones),
                    "share of attacks in patrol zones": round(covered, 2),
                    "zero zone-periods": round((y == 0).mean(), 3),
                    "zero zone-periods, busiest 5": round(
                        (panel[panel["zone"].isin(per_zone.index[:5])]["attacks"] == 0).mean(), 3),
                    "mean count when > 0": round(y[y > 0].mean(), 2),
                    "variance / mean": round(y.var() / y.mean(), 2),
                })
    return pd.DataFrame(rows)


def coverage_table(attacks, region, deg, ks=(1, 2, 3, 4, 5, 6, 8, 10)):
    """Share of each region's attacks that fall in the K busiest zones over 2010-24.
    In-sample, so it is a ceiling on what static hotspot patrolling could reach."""
    sub = assign_zone(attacks, region, deg)
    share = sub["zone"].value_counts().cumsum() / len(sub)
    return pd.Series({k: round(share.iloc[min(k, len(share)) - 1], 2) for k in ks},
                     name=f"{region} {deg}°")


def plot_zones(attacks, choices, path=None):
    """One map per region: land in grey, each grid cell shaded by its 2010-24 attack count,
    patrol zones outlined."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    from global_land_mask import globe

    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("blue_seq", ramp)
    ink, ink2, land = "#191919", "#666666", "#e3e3e3"

    fig, axes = plt.subplots(1, len(choices), figsize=(6 * len(choices), 5.6))
    axes = np.atleast_1d(axes)
    for ax, (region, deg) in zip(axes, choices.items()):
        _, lat0, lat1, lon0, lon1 = REGIONS[region]
        lats = np.linspace(lat0, lat1, 400)
        lons = np.linspace(lon0, lon1, 400)
        LON, LAT = np.meshgrid(lons, lats)
        ax.imshow(globe.is_land(LAT, LON), origin="lower", extent=(lon0, lon1, lat0, lat1),
                  cmap=LinearSegmentedColormap.from_list("land", ["#ffffff", land]),
                  interpolation="nearest", aspect="equal")
        sub = assign_zone(attacks, region, deg)
        counts = sub["zone"].value_counts()
        patrol = set(arm_zones(sub))
        cent = zone_centres(counts.index.tolist(), region, deg)
        norm = LogNorm(vmin=1, vmax=max(counts.max(), 2))
        for z, la, lo in cent[["zone", "lat", "lon"]].itertuples(index=False):
            ax.add_patch(Rectangle((lo - deg / 2, la - deg / 2), deg, deg,
                                   facecolor=cmap(norm(counts[z])), alpha=0.9,
                                   edgecolor=ink if z in patrol else "white",
                                   linewidth=1.2 if z in patrol else 0.5))
        ax.set_xlim(lon0, lon1)
        ax.set_ylim(lat0, lat1)
        ax.set_title(f"{region}: {deg}° grid\n{len(patrol)} patrol zones (outlined) "
                     f"of {len(counts)} with any attack",
                     fontsize=11, color=ink, loc="left")
        ax.tick_params(colors=ink2, labelsize=8)
        for s in ax.spines.values():
            s.set_color("#cccccc")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("attacks per cell, 2010-24 (log scale)", color=ink2, fontsize=8)
        cb.ax.tick_params(colors=ink2, labelsize=7)
    fig.text(0.01, 0.01, "Source: NGA ASAM, piracy/robbery and kidnapping/hijacking after cleaning. "
             "Patrol zone = cell with at least 5 attacks.", fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig
