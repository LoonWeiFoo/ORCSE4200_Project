"""Cleaning rules for the ASAM data: regions, hostility categories and quality checks.

Usage in a notebook:
    from asam_regions import clean_asam
    events, audit, review, pairs = clean_asam("Asam_data_download/All ASAM Events.shp")

events : one row per unique event, with region, hcat, is_attack and land flags
audit  : step-by-step record counts per region (put this in the report)
review : records whose stored coordinates disagree with the narrative, and what was done
pairs  : each near-duplicate beside the record it matched, to hand-check
"""
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from global_land_mask import globe  # uv add global-land-mask

# --------------------------------------------------------------------------
# 1. Regions: ASAM subregion code(s) AND a box (lat_min, lat_max, lon_min, lon_max)
#    The codes alone are too wide: 71 runs east to ~118E (all of Indonesia),
#    61-63 run from Mozambique to the Bay of Bengal and up the Red Sea.
# --------------------------------------------------------------------------
REGIONS = {
    "Malacca-Singapore": (["71"], -1.5, 7.5, 95.0, 106.0),
    "Gulf of Guinea": (["57"], -6.0, 7.0, -10.0, 12.0),
    "Aden-Somali": (["61", "62", "63"], -5.0, 18.0, 40.0, 65.0),
}

# --------------------------------------------------------------------------
# 2. Hostility categories from the numeric hostilityt code. Labels inferred
#    from the records under each code; NGA ships no code list.
#    The text field hostility_ is blank for most records from 2019 on.
# --------------------------------------------------------------------------
CODE_TO_CAT = {
    1: "Piracy / robbery", 6: "Piracy / robbery", 9: "Piracy / robbery", 11: "Piracy / robbery",
    4: "Kidnapping / hijacking", 7: "Kidnapping / hijacking",
    3: "Suspicious approach",
    2: "Military / state attack", 10: "Military / state attack",
}
MILITARY_WORDS = "MISSILE|UAV|DRONE|EXPLOSION|MILITARY|HOUTHI|ASBM|USV|PROJECTILE|STRUCK|NAVY"
ATTACK_CATS = ["Piracy / robbery", "Kidnapping / hijacking"]

# --------------------------------------------------------------------------
# 3. Coordinate corrections, decided by hand after reviewing every record
#    whose stored position differs from the narrative's by > 0.25 degrees.
#    Applied only where the narrative's position matches the place it names.
# --------------------------------------------------------------------------
CORRECTIONS = {  # reference: (lat, lon, reason)
    "2013-187": (4.0333, 8.0333, "stored 8W; text 008-02E near OFON field, Nigeria"),
    "2011-283": (14.1667, 52.3000, "stored 42.3E (Red Sea); text 052-18E, 114 NM NW of Socotra"),
    "2017-148": (3.9833, 6.7667, "stored 3.98S; text 03-59N, 50 NM SW of Port Harcourt"),
    "2014-193": (4.7167, -3.5000, "stored 3.5E; text 003-30W, 45 NM SE of Abidjan"),
    "2023-67": (3.9167, 98.7667, "stored 96.77E; text 098-46E, Belawan Anchorage"),
    "2010-223": (3.8300, 105.7812, "stored 3.23N; text 03-49.8N, 45 NM N of Pulau Mangkai"),
    "2022-250": (1.0500, 103.6333, "stored 1.50N (on land); text 01-03N, Singapore Strait TSS"),
    "2018-125": (4.8833, -1.6883, "stored 4.52N; text 04:53N 001:41.3W, anchored off Ghana"),
}
GAP_THRESHOLD = 0.25  # degrees, about 28 km

_POS = re.compile(
    r"(\d{1,2})\s*[-:°\s]\s*(\d{1,2}(?:\.\d+)?)\s*['’]?\s*([NS])\s*[-–,/\s]*\s*"
    r"(\d{1,3})\s*[-:°\s]\s*(\d{1,2}(?:\.\d+)?)\s*['’]?\s*([EW])"
)


def load_asam(path, start=2010, end=2024):
    gdf = gpd.read_file(path)
    gdf = gdf[gdf["year"].between(start, end)].copy()
    gdf["dateofocc"] = pd.to_datetime(gdf["dateofocc"])
    gdf["lon"] = gdf.geometry.x
    gdf["lat"] = gdf.geometry.y
    return gdf.reset_index(drop=True)


def text_position(description):
    """First position written in the narrative, e.g. '04-45N 006-59E', as (lat, lon)."""
    if not isinstance(description, str):
        return (np.nan, np.nan)
    m = _POS.search(description.replace("¿", "-"))
    if not m:
        return (np.nan, np.nan)
    d1, m1, h1, d2, m2, h2 = m.groups()
    if float(m1) >= 60 or float(m2) >= 60:
        return (np.nan, np.nan)
    lat = (int(d1) + float(m1) / 60) * (1 if h1 == "N" else -1)
    lon = (int(d2) + float(m2) / 60) * (1 if h2 == "E" else -1)
    return (lat, lon)


def check_coordinates(gdf):
    """Flag records whose stored position is far from the narrative's, then apply CORRECTIONS."""
    gdf = gdf.copy()
    pos = gdf["descriptio"].map(text_position)
    gdf["text_lat"] = [p[0] for p in pos]
    gdf["text_lon"] = [p[1] for p in pos]
    gdf["coord_gap"] = np.maximum((gdf["lat"] - gdf["text_lat"]).abs(),
                                  (gdf["lon"] - gdf["text_lon"]).abs())
    review = gdf.loc[gdf["coord_gap"] > GAP_THRESHOLD,
                     ["reference", "dateofocc", "lat", "lon", "text_lat", "text_lon",
                      "coord_gap", "descriptio"]].copy()
    review["action"] = review["reference"].map(
        lambda r: "corrected: " + CORRECTIONS[r][2] if r in CORRECTIONS else "kept stored position")
    gdf["coord_fixed"] = gdf["reference"].isin(CORRECTIONS)
    for ref, (lat, lon, _) in CORRECTIONS.items():
        rows = gdf["reference"] == ref
        gdf.loc[rows, ["lat", "lon"]] = [lat, lon]
    gdf["geometry"] = gpd.points_from_xy(gdf["lon"], gdf["lat"], crs=gdf.crs)
    return gdf, review.sort_values("coord_gap", ascending=False)


def tag_events(gdf):
    """Add region, hostility category and attack flag; keep only events in a study region."""
    gdf = gdf.copy()
    gdf["region"] = None
    for name, (codes, lat0, lat1, lon0, lon1) in REGIONS.items():
        inside = (gdf["subreg"].isin(codes)
                  & gdf["lat"].between(lat0, lat1)
                  & gdf["lon"].between(lon0, lon1))
        gdf.loc[inside, "region"] = name
    gdf["hcat"] = gdf["hostilityt"].map(CODE_TO_CAT).fillna("Other")
    text = gdf["hostility_"].fillna("").str.upper()
    gdf.loc[text.str.contains(MILITARY_WORDS), "hcat"] = "Military / state attack"
    gdf["is_attack"] = gdf["hcat"].isin(ATTACK_CATS)
    return gdf[gdf["region"].notna()].copy()


def flag_duplicates(gdf, max_deg=0.1, match_victim=True):
    """exact_dup: same date, position and narrative.
    near_dup: same region and date, within max_deg (~11 km) of an earlier record,
    and (if match_victim) the same victim type or one of them missing.
    The first record of each group is kept unflagged."""
    gdf = gdf.sort_values(["region", "dateofocc", "reference"]).copy()
    gdf["exact_dup"] = gdf.duplicated(["dateofocc", "lat", "lon", "descriptio"])
    near = {}
    for _, grp in gdf[~gdf["exact_dup"]].groupby(["region", "dateofocc"]):
        idx = list(grp.index)
        for i, a in enumerate(idx):
            if a in near:
                continue
            for b in idx[i + 1:]:
                if b in near:
                    continue
                close = (abs(gdf.at[a, "lat"] - gdf.at[b, "lat"]) < max_deg
                         and abs(gdf.at[a, "lon"] - gdf.at[b, "lon"]) < max_deg)
                va, vb = gdf.at[a, "victim_d"], gdf.at[b, "victim_d"]
                same_victim = missing(va) or missing(vb) or va == vb
                if close and (same_victim or not match_victim):
                    near[b] = a
    gdf["near_dup"] = gdf.index.isin(list(near))
    gdf["dup_of"] = pd.Series({b: gdf.at[a, "reference"] for b, a in near.items()}, dtype="object")
    return gdf


def flag_land(gdf, ring_deg=0.05):
    """on_land: the point falls on land in a 1 km land mask (ports, lagoons and rivers
    often do). inland: on land with no water within ~5 km in any direction."""
    gdf = gdf.copy()
    lat, lon = gdf["lat"].to_numpy(), gdf["lon"].to_numpy()
    on_land = globe.is_land(lat, lon)
    water_near = np.zeros(len(gdf), dtype=bool)
    for dy in (-ring_deg, 0, ring_deg):
        for dx in (-ring_deg, 0, ring_deg):
            if dy or dx:
                water_near |= ~globe.is_land(lat + dy, np.clip(lon + dx, -180, 180))
    gdf["on_land"] = on_land
    gdf["inland"] = on_land & ~water_near
    return gdf


def audit_table(tagged):
    """Record counts per region after each step."""
    regions = list(REGIONS)
    def by_region(mask):
        return tagged.loc[mask].groupby("region").size().reindex(regions, fill_value=0)
    rows = {
        "Events in region, 2010-24 (all types)": by_region(tagged.index == tagged.index),
        "  of which coordinates corrected": by_region(tagged["coord_fixed"]),
        "Exact duplicates removed": -by_region(tagged["exact_dup"]),
        "Near-duplicates removed": -by_region(tagged["near_dup"] & ~tagged["exact_dup"]),
        "Unique events": by_region(~tagged["exact_dup"] & ~tagged["near_dup"]),
        "  flagged on land (kept)": by_region(tagged["on_land"] & ~tagged["exact_dup"] & ~tagged["near_dup"]),
        "  flagged inland >5 km (kept)": by_region(tagged["inland"] & ~tagged["exact_dup"] & ~tagged["near_dup"]),
    }
    unique = ~tagged["exact_dup"] & ~tagged["near_dup"]
    for cat in ["Military / state attack", "Suspicious approach", "Other"]:
        rows[f"{cat} removed"] = -by_region(unique & (tagged["hcat"] == cat))
    rows["Attacks used in the model"] = by_region(unique & tagged["is_attack"])
    table = pd.DataFrame(rows).T
    table["Total"] = table.sum(axis=1)
    return table


def duplicate_pairs(tagged):
    """Side-by-side table of each near-duplicate and the record it matched, for hand-checking."""
    dups = tagged[tagged["near_dup"]]
    first = tagged.set_index("reference").loc[dups["dup_of"]]
    return pd.DataFrame({
        "region": dups["region"].values, "date": dups["dateofocc"].dt.date.values,
        "kept": dups["dup_of"].values, "kept_text": first["descriptio"].values,
        "dropped": dups["reference"].values, "dropped_text": dups["descriptio"].values,
        "same_incident (Y/N)": "",
    })


def clean_asam(path):
    raw = load_asam(path)
    fixed, review = check_coordinates(raw)
    tagged = flag_land(flag_duplicates(tag_events(fixed)))
    audit = audit_table(tagged)
    review = review[review["reference"].isin(tagged["reference"])]
    pairs = duplicate_pairs(tagged)
    events = tagged[~tagged["exact_dup"] & ~tagged["near_dup"]].copy()
    return events, audit, review, pairs

#Stricter Duplication
def missing(v):
    return pd.isna(v) or str(v).strip() == ""

def spike_table(events, region="Aden-Somali", years=range(2020, 2025)):
    """Events per year by category for one region, after cleaning."""
    sub = events[(events["region"] == region) & events["year"].isin(years)]
    table = pd.crosstab(sub["year"], sub["hcat"])
    table["All events"] = table.sum(axis=1)
    table["Attacks used"] = sub[sub["is_attack"]].groupby("year").size().reindex(table.index, fill_value=0)
    return table
