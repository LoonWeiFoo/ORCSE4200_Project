"""Dispersion checks and first count models (Poisson vs negative binomial).

Usage in a notebook (after clean_asam):
    from countmodels import model_panel, dispersion_table, fit_and_compare, zone_heterogeneity
    CHOICES = {"Malacca-Singapore": 0.25, "Gulf of Guinea": 1.0, "Aden-Somali": 2.0}
    panel = model_panel(attacks, "Malacca-Singapore", 0.25)
    dispersion_table(panel)
    comparison, coefs = fit_and_compare(panel, "Malacca-Singapore")
    zone_heterogeneity(panel)

Shared predictor (same for every model, so a comparison tests only the noise model):
    log mu_zt = b0 + season_t + b1 * log(1 + Y_z,t-1) + b2 * dist_coast_z (per 10 km)
Distance to anchorages is not available offline, so distance from the zone to the nearest
coastline (from a 1 km land mask) stands in for it. Say so in the write-up.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import ndimage, stats
from global_land_mask import globe

from asam_regions import REGIONS
from seasonality import ADEN_SEASON, MALACCA_SEASON
from zones import assign_zone

START, END = "2010-01", "2023-12"   # 2024 is partial, so it is left out of model fitting
TRAIN_END, TEST_YEARS = 2021, (2022, 2023)
MIN_EVENTS = 5                      # patrol zone = >= 5 attacks in the TRAINING years only

SEASONS = {"Malacca-Singapore": MALACCA_SEASON, "Aden-Somali": ADEN_SEASON}


def coast_distance_km(region, deg, zones, step=0.02):
    """Median distance (km) from the sea inside each grid cell to the nearest land."""
    _, lat0, lat1, lon0, lon1 = REGIONS[region]
    pad = 1.0  # look a degree beyond the box so coasts just outside still count
    lats = np.arange(lat0 - pad, lat1 + pad, step)
    lons = np.arange(lon0 - pad, lon1 + pad, step)
    LON, LAT = np.meshgrid(lons, lats)
    land = globe.is_land(LAT, LON)
    km_lat = 111.0 * step
    km_lon = 111.0 * step * np.cos(np.radians((lat0 + lat1) / 2))
    dist = ndimage.distance_transform_edt(~land, sampling=(km_lat, km_lon))
    out = {}
    for z in zones:
        r, c = map(int, z.split("_"))
        la, lo = lat0 + r * deg, lon0 + c * deg
        cell = (LAT >= la) & (LAT < la + deg) & (LON >= lo) & (LON < lo + deg) & ~land
        out[z] = float(np.median(dist[cell])) if cell.any() else 0.0
    return pd.Series(out, name="dist_coast_km")


def model_panel(attacks, region, deg):
    """Zone x month panel for 2010-23 with the shared predictor's covariates.
    Patrol zones are chosen from 2010-21 only, so the test years do not leak into the setup."""
    sub = assign_zone(attacks, region, deg)
    sub = sub[sub["dateofocc"] < "2024-01-01"]
    train_counts = sub[sub["dateofocc"].dt.year <= TRAIN_END]["zone"].value_counts()
    zones = train_counts[train_counts >= MIN_EVENTS].index.tolist()
    periods = pd.period_range(START, END, freq="M")
    sub["period"] = sub["dateofocc"].dt.to_period("M")
    counts = sub[sub["zone"].isin(zones)].groupby(["zone", "period"]).size()
    idx = pd.MultiIndex.from_product([zones, periods], names=["zone", "period"])
    p = counts.reindex(idx, fill_value=0).rename("y").reset_index()
    p = p.sort_values(["zone", "period"])
    p["lag_y"] = p.groupby("zone")["y"].shift(1)
    p["log_lag"] = np.log1p(p["lag_y"])
    p["year"] = p["period"].dt.year
    p["month"] = p["period"].dt.month
    season = SEASONS.get(region)
    p["season"] = p["month"].map(season) if season else "All year"
    dist = coast_distance_km(region, deg, zones)
    p["dist_coast_km"] = p["zone"].map(dist)
    p["dist10"] = p["dist_coast_km"] / 10            # per 10 km, so the coefficient is readable
    p["split"] = np.where(p["year"] <= TRAIN_END, "train",
                          np.where(p["year"].isin(TEST_YEARS), "test", "other"))
    return p.dropna(subset=["lag_y"]).reset_index(drop=True)


def dispersion_table(panel, split="train"):
    """Per zone: mean, variance/mean, observed share of zero months vs Poisson's exp(-mean).
    Note: a zone's variance over time also contains trend, so this overstates pure overdispersion
    a little; the model comparison below is the cleaner test."""
    d = panel[panel["split"] == split]
    g = d.groupby("zone")["y"]
    t = pd.DataFrame({"months": g.size(), "mean": g.mean(), "var": g.var(),
                      "zeros observed": g.apply(lambda s: (s == 0).mean())})
    t["var / mean"] = t["var"] / t["mean"]
    t["zeros if Poisson"] = np.exp(-t["mean"])
    t["excess zeros"] = t["zeros observed"] - t["zeros if Poisson"]
    return t.sort_values("mean", ascending=False).round(3)


def _formula(panel):
    terms = ["log_lag", "dist10"]
    if panel["season"].nunique() > 1:
        ref = {"Malacca-Singapore": "Inter-monsoon", "Aden-Somali": "Rest of year"}
        level = next((v for v in ref.values() if v in set(panel["season"])), None)
        terms.insert(0, f"C(season, Treatment('{level}'))")
    return "y ~ " + " + ".join(terms)


def _nb_logpmf(y, mu, alpha):
    """NB2 log-pmf: variance = mu + alpha * mu^2."""
    n = 1.0 / alpha
    return stats.nbinom.logpmf(y, n, n / (n + mu))


def fit_and_compare(panel, region=None):
    """Fit Poisson and NB2 on the training years; score both on the held-out years."""
    formula = _formula(panel)
    train, test = panel[panel["split"] == "train"], panel[panel["split"] == "test"]
    pois = smf.poisson(formula, train).fit(disp=0)
    nb = smf.negativebinomial(formula, train).fit(disp=0, maxiter=300)
    alpha = nb.params["alpha"]

    mu_p = pois.predict(test)
    mu_nb = nb.predict(test)
    rows = []
    for name, fit, ll_test, mu in [
        ("Poisson", pois, stats.poisson.logpmf(test["y"], mu_p).sum(), mu_p),
        ("Negative binomial", nb, _nb_logpmf(test["y"], mu_nb, alpha).sum(), mu_nb),
    ]:
        p0 = np.exp(-mu) if name == "Poisson" else np.exp(_nb_logpmf(0, mu, alpha))
        rows.append({
            "region": region, "model": name, "train log-lik": fit.llf,
            "AIC": fit.aic, "BIC": fit.bic,
            "test log-lik": ll_test, "test log-lik per zone-month": ll_test / len(test),
            "test zeros observed": (test["y"] == 0).mean(),
            "test zeros predicted": float(np.mean(p0)),
        })
    comparison = pd.DataFrame(rows)
    lr = 2 * (nb.llf - pois.llf)   # alpha = 0 is on the boundary, so halve the chi2(1) p-value
    comparison["LR test NB vs Poisson (p)"] = [np.nan, 0.5 * stats.chi2.sf(lr, 1)]
    coefs = pd.DataFrame({
        "Poisson rate ratio": np.exp(pois.params),
        "NB rate ratio": np.exp(nb.params.drop("alpha")),
        "NB p-value": nb.pvalues.drop("alpha"),
    })
    coefs.loc["alpha (NB dispersion)", "NB rate ratio"] = alpha
    return comparison.round(3), coefs.round(3)


def zone_heterogeneity(panel, split="train"):
    """Gamma-Poisson fit to zone totals: each zone's rate is lambda_z = lambda * u_z with
    u_z ~ Gamma(shape=1/a, scale=a). Fitting a negative binomial to one total per zone
    (exposure = months observed) gives a, the between-zone heterogeneity. This, not the
    observation-level alpha above, is the Thompson sampling prior on zone multipliers."""
    d = panel[panel["split"] == split]
    totals = d.groupby("zone")["y"].agg(total="sum", months="size").reset_index()
    fit = smf.negativebinomial("total ~ 1", totals,
                               exposure=totals["months"]).fit(disp=0, maxiter=300)
    a = fit.params["alpha"]
    base = np.exp(fit.params["Intercept"])
    return pd.Series({
        "zones": len(totals),
        "mean attacks per zone-month": base,
        "between-zone heterogeneity a": a,
        "gamma prior shape (1/a)": 1 / a,
        "gamma prior rate (1/(a * mean))": 1 / (a * base),
        "90% of zone multipliers between": "{:.2f} and {:.2f}".format(
            *stats.gamma.ppf([0.05, 0.95], 1 / a, scale=a)),
    })
