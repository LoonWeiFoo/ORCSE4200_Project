"""Phase 3: the patrol simulator, its calibration and checks.

The true process for zone z in month t (vectorised over R replications, arrays R x Z):

    lambda_zt = theta_zt * season(t) * level(t) * lagmult(A_z,t-1) / lag_norm / rho

    theta_zt   zone base rate (reported attacks per month). Starts at the zone's empirical-Bayes
               rate from Phase 2 and drifts: log theta' = (1-phi) mu_z + phi log theta + sigma eps,
               mu_z = log theta_bar_z - v/2 with v = sigma^2/(1-phi^2), so E[theta] = theta_bar.
               With probability p_jump a month, every zone's theta_bar is redrawn from the
               Gamma(a, b) prior (a reshuffle of hotspots).
    season(t)  monthly multiplier from the zone-fixed-effects NB2, scaled to average 1.
    level(t)   regime multiplier (Aden) from the same fit, scaled to average 1 over 2010-21.
    lagmult    exp(beta_lag * log(1 + min(A_{t-1}, cap))), with the WITHIN-zone lag coefficient.
    A_zt       ~ NB2(mean lambda_zt after deterrence and displacement, alpha_within).

Zone-constant covariates (distance to coast, anchored share) are absorbed into theta_bar; they
still enter through deterrence (delta_z) and interdiction (q_z).

Usage in 03_simulator.ipynb:
    sm = fit_sim_model(panel, change_points)                    # 3.1
    params = build_params(sm, prior_row, zones_info, ...)       # 3.1-3.2
    obs = drift_stats(observed_counts(panel), periods)          # 3.3 targets
    grid = calibrate(params, obs, sigmas, p_jumps)              # 3.3
    sim = Simulator(params, R=300, seed=1000, rho=0.5, ...)     # 3.4
    hist = sim.warm_start(12); out = sim.step(mask)
"""
import json
import warnings
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm_api
from scipy import stats

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def to_period(s):
    """Monthly periods from whatever the parquet round trip returned."""
    return pd.PeriodIndex(pd.Series(s).astype(str).str[:7], freq="M")


def regime_index(periods, starts):
    """Regime number for each period, given regime start months (first = sample start)."""
    periods = to_period(periods)
    starts = [pd.Period(s, "M") for s in starts[1:]]
    return np.array([sum(p >= s for s in starts) for p in periods], dtype=int)


# ---------------------------------------------------------------------------
# 3.1 The simulator's own rate model: NB2 with zone fixed effects
# ---------------------------------------------------------------------------
def fit_sim_model(panel, change_points=None, lag_cap=5, train_end=2021):
    """Zone-fixed-effects NB2 on 2010-21. Returns the within-zone lag coefficient, the
    within-zone alpha, season and regime multipliers, and the pooled fit for comparison.
    change_points: list of regime start months ('YYYY-MM'), first = sample start; [] = none."""
    p = panel[panel["year"] <= train_end].copy()
    p["period"] = to_period(p["period"])
    p["lag_c"] = np.log1p(np.minimum(p["lag_y"], lag_cap))
    terms = ["C(zone)", "lag_c"]
    has_season = p["season"].nunique() > 1
    if has_season:
        terms.insert(1, "C(season)")
    cps = list(change_points or [])
    if len(cps) > 1:
        p["regime"] = regime_index(p["period"], cps).astype(str)
        terms.append("C(regime)")
    rhs = " + ".join(terms)
    y, X = patsy.dmatrices("y ~ " + rhs, p, return_type="dataframe")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm_api.NegativeBinomialP(y, X, p=2).fit(disp=0, maxiter=1000)
    b = res.params

    # season multiplier by calendar month, scaled to average 1 over the 12 months
    month_season = p.groupby("month")["season"].first()
    season_mult = np.ones(12)
    if has_season:
        levels = sorted(p["season"].unique())
        coef = {lv: b.get(f"C(season)[T.{lv}]", 0.0) for lv in levels}
        season_mult = np.array([np.exp(coef[month_season.get(m, levels[0])]) for m in range(1, 13)])
        season_mult /= season_mult.mean()

    # regime multiplier, scaled to average 1 over the training months
    regime_mult = [1.0]
    if len(cps) > 1:
        r = p["regime"].astype(int)
        raw = np.array([np.exp(b.get(f"C(regime)[T.{k}]", 0.0)) for k in range(len(cps))])
        weights = np.bincount(r.groupby(p["period"]).first(), minlength=len(cps))
        regime_mult = list(raw / (raw * weights).sum() * weights.sum())

    beta_lag = b["lag_c"]
    lag_norm = float(np.exp(beta_lag * p["lag_c"]).mean())
    ci = res.conf_int()
    return {
        "rhs": rhs, "result": res, "beta_lag": float(beta_lag),
        "beta_lag_ci": [float(ci.loc["lag_c", 0]), float(ci.loc["lag_c", 1])],
        "alpha": float(b["alpha"]),
        "alpha_ci": [float(ci.loc["alpha", 0]), float(ci.loc["alpha", 1])],
        "season_mult": [float(v) for v in season_mult],
        "regime_starts": cps if len(cps) > 1 else [],
        "regime_mult": [float(v) for v in regime_mult],
        "lag_cap": lag_cap, "lag_norm": lag_norm,
    }


# ---------------------------------------------------------------------------
# 3.2 Zone geometry: sea area, neighbours, interdiction and deterrence
# ---------------------------------------------------------------------------
def zone_geometry(zones, lat0, lon0, deg, n=20):
    """Sea area (km^2) of each grid cell and the 8-neighbour adjacency among patrol zones."""
    from global_land_mask import globe
    rc = pd.Series(zones).str.split("_", expand=True).astype(int).to_numpy()
    areas = []
    for r, c in rc:
        la = lat0 + (r + (np.arange(n) + 0.5) / n) * deg
        lo = lon0 + (c + (np.arange(n) + 0.5) / n) * deg
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        sea = (~globe.is_land(LA, LO)).mean()
        km = 111.32 * deg
        areas.append(km * km * np.cos(np.radians(lat0 + (r + 0.5) * deg)) * max(sea, 0.02))
    d = np.abs(rc[:, None, :] - rc[None, :, :]).max(axis=2)
    adj = (d == 1).astype(float)
    return np.array(areas), adj


def interdiction_q(areas, mode="uniform", uniform_q=0.5, median_q=0.5):
    """Uniform q, or Koopman's random-search q_z = 1 - exp(-kappa / area_z),
    with kappa set so the median zone has q = median_q."""
    if mode == "uniform":
        return np.full(len(areas), uniform_q)
    kappa = -np.log(1 - median_q) * np.median(areas)
    return 1 - np.exp(-kappa / np.asarray(areas))


def deterrence_weights(anchored_share=None, areas=None, source="anchored_share"):
    """h_z scaled to mean 1: anchored share, or inverse sea area."""
    h = np.asarray(anchored_share if source == "anchored_share" else 1 / np.asarray(areas), float)
    return h / h.mean() if h.mean() > 0 else np.ones_like(h)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class SimParams:
    region: str
    zones: list
    theta0: list                 # starting zone base rates (reported attacks / month)
    prior_a: float               # Gamma(a, b) prior for redraws
    prior_b: float
    beta_lag: float
    alpha: float
    lag_cap: int
    lag_norm: float
    season_mult: list            # 12 values, Jan..Dec
    regime_starts: list = field(default_factory=list)
    regime_mult: list = field(default_factory=lambda: [1.0])
    sea_area: list = field(default_factory=list)
    anchored_share: list = field(default_factory=list)
    adjacency: list = field(default_factory=list)
    phi: float = 0.95
    sigma: float = 0.1
    p_jump: float = 0.0
    hurdle: dict = field(default_factory=dict)   # shape of the hurdle variant (E6), optional

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


def build_params(sm, region, zones, prior, sea_area, adjacency, anchored_share, phi=0.95):
    """prior: DataFrame with columns zone, y, T, eb_a, eb_b (prior_{region}.csv from Phase 2)."""
    pr = prior.set_index("zone").loc[zones]
    a, b = float(pr["eb_a"].iloc[0]), float(pr["eb_b"].iloc[0])
    theta0 = ((a + pr["y"]) / (b + pr["T"])).to_numpy()      # empirical-Bayes zone rates
    return SimParams(region=region, zones=list(zones), theta0=list(map(float, theta0)),
                     prior_a=a, prior_b=b, beta_lag=sm["beta_lag"], alpha=sm["alpha"],
                     lag_cap=sm["lag_cap"], lag_norm=sm["lag_norm"],
                     season_mult=sm["season_mult"], regime_starts=sm["regime_starts"],
                     regime_mult=sm["regime_mult"], sea_area=list(map(float, sea_area)),
                     anchored_share=list(map(float, anchored_share)),
                     adjacency=np.asarray(adjacency).astype(int).tolist(), phi=phi)


# ---------------------------------------------------------------------------
# Hurdle variant (E6): same mean, hurdle-shaped zeros
# ---------------------------------------------------------------------------
def hurdle_shape(hurdle_model, train_rows):
    """Summarise the Phase 2 hurdle as logit P(any) = a + b log(mean), plus its count-part alpha.
    hurdle_model: ratemodels.RateModel loaded from rate_model_{region}_hurdle.json."""
    p = np.clip(hurdle_model.p_any(train_rows), 1e-6, 1 - 1e-6)
    m = np.clip(hurdle_model.expected(train_rows), 1e-6, None)
    X = np.column_stack([np.ones(len(m)), np.log(m)])
    coef = np.linalg.lstsq(X, np.log(p / (1 - p)), rcond=None)[0]
    # a truncated-NB alpha that runs off to a huge value means the count part is close to
    # geometric and badly identified; cap it so draws stay sensible (the raw value is kept)
    return {"a": float(coef[0]), "b": float(coef[1]),
            "alpha": float(min(hurdle_model.alpha, 20.0)), "alpha_raw": float(hurdle_model.alpha)}


def _hurdle_draw(lam, shape, rng):
    n = 1 / shape["alpha"]
    pi = 1 / (1 + np.exp(-(shape["a"] + shape["b"] * np.log(np.maximum(lam, 1e-9)))))
    pi = np.minimum(pi, np.maximum(lam, 1e-12) * 0.999)          # mean must be reachable
    target = lam / np.maximum(pi, 1e-12)                           # mean count given >= 1
    grid = np.logspace(-6, 3, 400)
    g = grid / (1 - (n / (n + grid)) ** n)                         # E[count | >= 1] at NB mean mu
    mu = np.exp(np.interp(np.log(np.maximum(target, g[0])), np.log(g), np.log(grid)))
    q = n / (n + mu)
    p0 = q ** n
    u = p0 + rng.random(lam.shape) * (1 - p0)
    k = stats.nbinom.ppf(np.clip(u, 0, 1 - 1e-12), n, q)
    k = np.where(np.isfinite(k), k, 1).astype(int)
    return np.where(rng.random(lam.shape) < pi, np.maximum(k, 1), 0)


# ---------------------------------------------------------------------------
# 3.2 / 3.4 The environment
# ---------------------------------------------------------------------------
class Simulator:
    """R parallel replications of one region.

        sim = Simulator(params, R=300, seed=1000, rho=0.5, q_mode="uniform",
                        delta_bar=0.2, psi=0.5, h_source="anchored_share", start="2013-01")
        history = sim.warm_start(12)      # (R, 12, Z) reported counts, no patrols
        out = sim.step(mask)              # mask: (R, Z) bool, True = patrolled this month

    out (all arrays R x Z unless noted):
        observed       what the agency sees: all attempts if patrolled, else reported only
        patrolled      the mask
        reported       reported attacks, every zone
        attacks        true attacks (attempts)
        interdictions  interdicted attacks (patrolled zones only)
        exp_actual     (R,) expected attacks this month given the patrols
        exp_nopatrol   (R,) expected attacks this month with no patrols anywhere
        prevented      (R,) exp_nopatrol - exp_actual + interdictions
        exp_prevented  (R,) the same with expected interdictions (less noisy; used for regret)
        period         the calendar month (pd.Period)
    """

    def __init__(self, params, R=100, seed=0, rho=0.5, q_mode="uniform", uniform_q=0.5,
                 median_q=0.5, delta_bar=0.0, psi=0.0, h_source="anchored_share",
                 start="2013-01", draw="nb2"):
        self.P, self.R, self.rho, self.psi, self.draw = params, R, rho, psi, draw
        self.rng = np.random.default_rng(seed)
        # zone drift has its own stream, so every policy run with the same seed sees the same
        # theta path (common random numbers); attack draws use self.rng
        self.rng_theta = np.random.default_rng([seed, 1])
        self.Z = len(params.zones)
        area = np.asarray(params.sea_area) if params.sea_area else np.ones(self.Z)
        self.q = interdiction_q(area, q_mode, uniform_q, median_q)
        h = deterrence_weights(params.anchored_share, area, h_source)
        self.delta = np.clip(delta_bar * h, 0, 0.95)
        adj = np.asarray(params.adjacency, float) if params.adjacency else np.zeros((self.Z, self.Z))
        deg = adj.sum(1, keepdims=True)
        self.share_to = np.divide(adj, deg, out=np.zeros_like(adj), where=deg > 0)  # row z -> its neighbours
        self.season = np.asarray(params.season_mult)
        self.v = params.sigma ** 2 / (1 - params.phi ** 2) if params.phi < 1 else 0.0
        self.period = pd.Period(start, "M")
        self.reset()

    # state -----------------------------------------------------------------
    def reset(self):
        P, R, Z = self.P, self.R, self.Z
        self.log_bar = np.tile(np.log(np.asarray(P.theta0)), (R, 1))
        mu = self.log_bar - self.v / 2
        self.log_theta = mu + np.sqrt(self.v) * self.rng_theta.standard_normal((R, Z))
        self.lag = np.zeros((R, Z))
        return self

    def level(self, period):
        if not self.P.regime_starts:
            return 1.0
        k = regime_index([period], self.P.regime_starts)[0]
        return self.P.regime_mult[k]

    def base_rate(self):
        """True-attack rate before patrols, (R, Z)."""
        P = self.P
        lagmult = np.exp(P.beta_lag * np.log1p(np.minimum(self.lag, P.lag_cap))) / P.lag_norm
        return (np.exp(self.log_theta) * self.season[self.period.month - 1]
                * self.level(self.period) * lagmult / self.rho)

    def _draw(self, lam):
        if self.draw == "hurdle":
            return _hurdle_draw(lam, self.P.hurdle, self.rng)
        n = 1 / self.P.alpha
        return self.rng.negative_binomial(n, n / (n + np.maximum(lam, 1e-12)))

    def _evolve(self):
        P = self.P
        jump = self.rng_theta.random(self.R) < P.p_jump
        new = self.rng_theta.gamma(P.prior_a, 1 / P.prior_b, size=(self.R, self.Z))   # drawn every month
        if jump.any():
            new = new[jump]
            self.log_bar[jump] = np.log(np.maximum(new, 1e-4))
        mu = self.log_bar - self.v / 2
        self.log_theta = ((1 - P.phi) * mu + P.phi * self.log_theta
                          + P.sigma * self.rng_theta.standard_normal((self.R, self.Z)))
        return jump

    # one month ---------------------------------------------------------------
    def step(self, mask=None):
        mask = np.zeros((self.R, self.Z), bool) if mask is None else np.asarray(mask, bool)
        lam0 = self.base_rate()
        deterred = lam0 * self.delta * mask
        lam = lam0 - deterred + self.psi * deterred @ self.share_to
        A = self._draw(lam)
        reported = self.rng.binomial(A, self.rho)
        inter = np.where(mask, self.rng.binomial(A, np.broadcast_to(self.q, A.shape)), 0)
        out = {
            "period": self.period,
            "patrolled": mask,
            "observed": np.where(mask, A, reported),
            "reported": reported,
            "attacks": A,
            "interdictions": inter,
            "exp_actual": lam.sum(1),
            "exp_nopatrol": lam0.sum(1),
        }
        out["prevented"] = out["exp_nopatrol"] - out["exp_actual"] + inter.sum(1)
        out["exp_prevented"] = out["exp_nopatrol"] - out["exp_actual"] + (lam * self.q * mask).sum(1)
        self.lag = self.rho * A                 # lag on the reported scale, as the lag coefficient was estimated
        out["jump_after"] = self._evolve()      # (R,) True where hotspots reshuffle from next month
        self.period += 1
        return out

    def warm_start(self, months=12):
        """Months of reported-only history with no patrols, as a real agency would have."""
        return np.stack([self.step()["reported"] for _ in range(months)], axis=1)

    def run_unpatrolled(self, months):
        """Reported counts (R, months, Z) with no patrols, for calibration."""
        return np.stack([self.step()["reported"] for _ in range(months)], axis=1)


# ---------------------------------------------------------------------------
# 3.3 Drift statistics and simulated method of moments
# ---------------------------------------------------------------------------
TARGETS = ["hotspot_score", "concentration", "spearman", "empty_share", "annual_cv"]


def _rank(x):
    return stats.rankdata(x)


def drift_stats(Y, periods, top=3, min_attacks=20):
    """The five calibration statistics for each replication.
    Y: (R, T, Z) monthly counts; periods: the T calendar months. Annual statistics use full
    calendar years only; hotspot, concentration and Spearman use years with >= min_attacks."""
    periods = to_period(periods)
    years = np.asarray(periods.year)
    full = [y for y in np.unique(years) if (years == y).sum() == 12]
    C = np.stack([Y[:, years == y, :].sum(1) for y in full], axis=1)      # (R, nyears, Z)
    rows = []
    for r in range(Y.shape[0]):
        c = C[r]
        tot = c.sum(1)
        ok = tot >= min_attacks
        topk = np.argsort(-c, axis=1, kind="stable")[:, :top]
        share_own = np.array([c[i, topk[i]].sum() / tot[i] if tot[i] else np.nan for i in range(len(c))])
        hs, w, sp = [], [], []
        for i in range(1, len(c)):
            if ok[i] and ok[i - 1]:
                hs.append(c[i, topk[i - 1]].sum() / c[i, topk[i]].sum())
                w.append(tot[i])
                if c[i - 1].std() > 0 and c[i].std() > 0:
                    sp.append(np.corrcoef(_rank(c[i - 1]), _rank(c[i]))[0, 1])
        rows.append({
            "hotspot_score": np.average(hs, weights=w) if hs else np.nan,
            "concentration": np.average(share_own[ok], weights=tot[ok]) if ok.any() else np.nan,
            "spearman": np.mean(sp) if sp else np.nan,
            "empty_share": (Y[r] == 0).mean(),
            "annual_cv": tot.std(ddof=1) / tot.mean() if tot.mean() > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def observed_counts(panel, zones, first="2010-02", last="2023-12"):
    """Observed (1, T, Z) counts and periods, zones in the simulator's order."""
    p = panel.copy()
    p["period"] = to_period(p["period"])
    p = p[(p["period"] >= pd.Period(first, "M")) & (p["period"] <= pd.Period(last, "M"))]
    w = p.pivot_table(index="period", columns="zone", values="y", aggfunc="sum").reindex(columns=zones)
    return w.to_numpy()[None, :, :], w.index


def simulate_unpatrolled(params, R, seed, first="2010-02", last="2023-12", **kw):
    sim = Simulator(params, R=R, seed=seed, rho=1.0, delta_bar=0.0, start=first, **kw)
    T = (pd.Period(last, "M") - pd.Period(first, "M")).n + 1
    return sim.run_unpatrolled(T), pd.period_range(first, last, freq="M")


def calibrate(params, observed, sigmas, p_jumps, phi=0.95, reps=50, seed=0,
              first="2010-02", last="2023-12"):
    """Grid search over sigma x p_jump. Distance = sum over targets of
    ((simulated mean - observed) / simulated sd)^2. Returns the grid table and the
    simulated statistics of every cell."""
    from dataclasses import replace
    rows, sims = [], {}
    for s in sigmas:
        for pj in p_jumps:
            prm = replace(params, sigma=float(s), p_jump=float(pj), phi=float(phi))
            Y, per = simulate_unpatrolled(prm, reps, seed, first, last)
            st = drift_stats(Y, per)
            sims[(s, pj)] = st
            m, sd = st.mean(), st.std(ddof=1).replace(0, np.nan)
            z = ((m - observed) / sd)[TARGETS]
            rows.append({"sigma": s, "p_jump": pj, "distance": float((z ** 2).sum(skipna=True)),
                         **{f"sim_{t}": m[t] for t in TARGETS}})
    grid = pd.DataFrame(rows).sort_values("distance").reset_index(drop=True)
    return grid, sims


def plot_calibration(sims_best, observed, region_names, path=None):
    """A3: simulated distribution of each statistic at the chosen cell, observed value marked.
    sims_best: {region: DataFrame of drift_stats}; observed: {region: Series}."""
    import matplotlib.pyplot as plt
    regs = list(sims_best)
    labels = {"hotspot_score": "hotspot score", "concentration": "top-3 concentration",
              "spearman": "year-to-year Spearman", "empty_share": "empty zone-months",
              "annual_cv": "CV of annual totals"}
    fig, axes = plt.subplots(len(regs), len(TARGETS), figsize=(3.1 * len(TARGETS), 2.4 * len(regs)))
    axes = np.atleast_2d(axes)
    for i, reg in enumerate(regs):
        for j, t in enumerate(TARGETS):
            ax = axes[i, j]
            v = sims_best[reg][t].dropna()
            if len(v):
                ax.hist(v, bins=15, color="#c9d6e8", edgecolor="white")
            if np.isfinite(observed[reg][t]):
                ax.axvline(observed[reg][t], color="#c0392b", lw=2)
            if i == 0:
                ax.set_title(labels[t], fontsize=10)
            if j == 0:
                ax.set_ylabel(region_names[reg], fontsize=10)
            ax.tick_params(labelsize=7)
            ax.set_yticks([])
    fig.text(0.01, 0.005, "Bars: simulated replications at the calibrated (sigma, p_jump). "
             "Red line: observed 2010-23.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    if path:
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Sanity check: refit the simulator's model on simulated panels
# ---------------------------------------------------------------------------
def recovery_check(params, sm, panel, reps=20, seed=0, first="2010-02", last="2021-12"):
    """Simulate with rho = 1 and no patrols, refit the zone-fixed-effects NB2 on each simulated
    panel, and compare the within-zone lag coefficient and alpha with the data estimates."""
    Y, per = simulate_unpatrolled(params, reps, seed, first, last)
    month_season = panel.groupby("month")["season"].first()
    est = []
    for r in range(reps):
        d = pd.DataFrame(Y[r], index=per, columns=params.zones).stack().rename("y").reset_index()
        d.columns = ["period", "zone", "y"]
        d = d.sort_values(["zone", "period"])
        d["lag_y"] = d.groupby("zone")["y"].shift(1)
        d = d.dropna(subset=["lag_y"])
        d["year"] = d["period"].dt.year
        d["month"] = d["period"].dt.month
        d["season"] = d["month"].map(month_season).fillna("All year")
        d = d[d.groupby("zone")["y"].transform("sum") > 0]          # a zone with no attacks has no FE
        try:
            f = fit_sim_model(d, params.regime_starts, params.lag_cap, train_end=9999)
            est.append({"beta_lag": f["beta_lag"], "alpha": f["alpha"],
                        "converged": bool(f["result"].mle_retvals.get("converged", True))})
        except Exception:
            continue
    est = pd.DataFrame(est)
    ok = est["converged"] & est["alpha"].between(0, 50) & (est["beta_lag"].abs() < 10)
    good = est[ok]
    out = []
    for k, ci in [("beta_lag", sm["beta_lag_ci"]), ("alpha", sm["alpha_ci"])]:
        out.append({"parameter": k, "data_estimate": round(sm[k], 3),
                    "data_95ci": f"{ci[0]:.3f} to {ci[1]:.3f}",
                    "sim_median": round(good[k].median(), 3),
                    "sim_iqr": f"{good[k].quantile(0.25):.3f} to {good[k].quantile(0.75):.3f}",
                    "share_of_sims_in_ci": round(good[k].between(*ci).mean(), 2),
                    "n_sims": len(good), "n_failed": int((~ok).sum())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# A simple policy, only to check the environment end to end (Phase 4 has the real ones)
# ---------------------------------------------------------------------------
def static_hotspot_mask(history, K):
    """Patrol the K zones with the most reported attacks in the warm-start history, every month."""
    tot = history.sum(1)                                   # (R, Z)
    idx = np.argsort(-tot, axis=1, kind="stable")[:, :K]
    mask = np.zeros_like(tot, bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask
