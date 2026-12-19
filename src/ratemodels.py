"""Phase 2: rate model ladder, rolling-origin validation, level shifts, between-zone prior.

Works on the panels written by model_panel (panels/{key}.parquet): one row per zone-month with
y, log_lag, season, dist10, anchored_share, year, split.

Usage in 02_models.ipynb:
    import ratemodels as rm
    tab, fits = rm.ladder(panel, rhs)                 # 2.1  -> T2 rows
    roll = rm.rolling_origin(panel, rhs)              # 2.2  -> A1
    cps  = rm.change_points(panel)                    # 2.3
    prior = rm.zone_prior(panel)                      # 2.4  -> A2
    rr = rm.rate_ratios(fits["M2"])                   # 2.5  -> T3
"""
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

TRAIN_END = 2021
TEST_YEARS = (2022, 2023)
FLOOR = 0.01          # smallest monthly rate the naive forecasters may predict

# ---------------------------------------------------------------------------
# Model ladder. Each entry builds a model from (y, X); the same builder scores
# new data, so held-out log-likelihoods use exactly the fitted distribution.
# ---------------------------------------------------------------------------
MODELS = {
    "M1 Poisson": lambda y, X: sm.Poisson(y, X),
    "M2 NB2": lambda y, X: sm.NegativeBinomialP(y, X, p=2),
    "M3 ZINB": lambda y, X: ZeroInflatedNegativeBinomialP(
        y, X, exog_infl=np.ones((len(y), 1)), inflation="logit", p=2),
    "M4 Hurdle NB": lambda y, X: LogitNBHurdle(y, X),
}


class LogitNBHurdle:
    """Hurdle model: a logit for "any attack this month" and a zero-truncated NB2 for how
    many, given at least one. The two parts are fitted separately (the likelihood factors).
    statsmodels' HurdleCountModel is unstable on sparse panels, so this is written out."""

    def __init__(self, y, X):
        self.y = np.asarray(y, float)
        self.X = np.asarray(X, float)
        self.names = list(X.columns) if hasattr(X, "columns") else [f"x{i}" for i in range(self.X.shape[1])]

    @staticmethod
    def _trunc_ll(theta, y, X):
        b, alpha = theta[:-1], np.exp(theta[-1])
        mu = np.exp(np.clip(X @ b, -30, 30))
        n = 1 / alpha
        lp = (gammaln(y + n) - gammaln(n) - gammaln(y + 1)
              + n * np.log(n / (n + mu)) + y * np.log(mu / (n + mu)))
        p0 = (n / (n + mu)) ** n
        return lp - np.log1p(-p0)

    def fit(self, disp=0, maxiter=500, **kw):
        pos = self.y > 0
        self.logit = sm.Logit(pos.astype(float), self.X).fit(disp=0, maxiter=maxiter)
        yp, Xp = self.y[pos], self.X[pos]
        start = np.r_[np.linalg.lstsq(Xp, np.log(yp), rcond=None)[0], np.log(0.5)]
        r = minimize(lambda t: -self._trunc_ll(t, yp, Xp).sum(), start, method="BFGS",
                     options={"maxiter": maxiter * 10})
        self.theta = r.x
        from statsmodels.tools.numdiff import approx_hess
        try:      # covariance of the count part (betas and log alpha) from the numerical Hessian
            self.cov_count = np.linalg.inv(approx_hess(r.x, lambda t: -self._trunc_ll(t, yp, Xp).sum()))
        except np.linalg.LinAlgError:
            self.cov_count = np.full((len(r.x), len(r.x)), np.nan)
        self.params = pd.Series(np.r_[self.logit.params, r.x[:-1], np.exp(r.x[-1])],
                                index=[f"zero_{c}" for c in self.names] + self.names + ["alpha"])
        self.llf = self.logit.llf - r.fun
        k = len(self.params)
        self.aic, self.bic = -2 * self.llf + 2 * k, -2 * self.llf + k * np.log(len(self.y))
        ok = r.success or r.status == 2          # status 2 = stopped at machine precision
        self.mle_retvals = {"converged": bool(self.logit.mle_retvals["converged"] and ok)}
        return self

    def obs_ll(self, y, X):
        y, X = np.asarray(y, float), np.asarray(X, float)
        p_pos = np.clip(self.logit.predict(X), 1e-12, 1 - 1e-12)
        out = np.log1p(-p_pos)
        pos = y > 0
        out[pos] = np.log(p_pos[pos]) + self._trunc_ll(self.theta, y[pos], X[pos])
        return out


def design(panel, rhs):
    """y and X for a formula right-hand side, e.g. 'C(season) + log_lag + dist10'."""
    y, X = patsy.dmatrices(f"y ~ {rhs}", panel, return_type="dataframe")
    return y.iloc[:, 0], X


def design_like(panel, X_train, rhs):
    """X for new data with the same columns (and season levels) as the training X."""
    X = patsy.build_design_matrices([X_train.design_info], panel, return_type="dataframe")[0]
    return X


def fit(name, y, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = MODELS[name](y, X).fit(disp=0, maxiter=500)
    return res


def obs_ll(name, res, y, X):
    """Per-observation log-likelihood of the fitted model on (y, X)."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if hasattr(res, "obs_ll"):
            return res.obs_ll(y, X)
        return MODELS[name](np.asarray(y, float), np.asarray(X, float)).loglikeobs(np.asarray(res.params))


def zero_prob(name, res, X):
    """Predicted P(y = 0) for each row of X."""
    return np.exp(obs_ll(name, res, np.zeros(len(X)), X))


def vuong(ll1, ll2):
    """Vuong statistic for non-nested models; positive favours model 1."""
    m = ll1 - ll2
    v = np.sqrt(len(m)) * m.mean() / m.std(ddof=1)
    return v, 2 * stats.norm.sf(abs(v))


# ---------------------------------------------------------------------------
# 2.1 Fit the ladder on 2010-21, score on 2022-23
# ---------------------------------------------------------------------------
def ladder(panel, rhs, models=None, train_end=TRAIN_END, test_years=TEST_YEARS):
    """Fit each model on the training years; return the T2 rows and the fitted results."""
    models = models or list(MODELS)
    tr = panel[panel["year"] <= train_end]
    te = panel[panel["year"].isin(test_years)]
    ytr, Xtr = design(tr, rhs)
    Xte = design_like(te, Xtr, rhs)
    yte = te["y"].to_numpy()

    fits, ll_tr, rows = {}, {}, []
    for name in models:
        try:
            res = fit(name, ytr, Xtr)
        except Exception as e:                        # report the failure, carry on
            rows.append({"model": name, "note": f"failed: {type(e).__name__}"})
            continue
        fits[name] = res
        ll_tr[name] = obs_ll(name, res, ytr, Xtr)
        ll_te = obs_ll(name, res, yte, Xte)
        ok = np.isfinite(ll_te).all() and np.isfinite(res.llf)
        rows.append({
            "model": name,
            "converged": bool(res.mle_retvals.get("converged", True)) and ok,
            "AIC": round(res.aic, 1), "BIC": round(res.bic, 1),
            "train_ll": round(res.llf, 1),
            "test_ll": round(ll_te.sum(), 1),
            "test_ll_per_obs": round(ll_te.mean(), 4),
            "test_zero_obs": round((yte == 0).mean(), 3),
            "test_zero_pred": round(zero_prob(name, res, Xte).mean(), 3),
        })
    t = pd.DataFrame(rows)
    t["n_train"], t["n_test"] = len(ytr), len(yte)

    # Poisson vs NB2: nested, alpha = 0 on the boundary -> half chi-square(1)
    if {"M1 Poisson", "M2 NB2"} <= fits.keys():
        lr = 2 * (fits["M2 NB2"].llf - fits["M1 Poisson"].llf)
        t.loc[t["model"] == "M2 NB2", "LR_vs_M1"] = round(lr, 1)
        t.loc[t["model"] == "M2 NB2", "LR_p"] = 0.5 * stats.chi2.sf(lr, 1)
    # NB2 vs ZINB / hurdle: non-nested -> Vuong (positive favours NB2)
    for other in ("M3 ZINB", "M4 Hurdle NB"):
        if {"M2 NB2", other} <= fits.keys():
            v, p = vuong(ll_tr["M2 NB2"], ll_tr[other])
            t.loc[t["model"] == other, "vuong_NB2_vs_this"] = round(v, 2)
            t.loc[t["model"] == other, "vuong_p"] = p
    return t, fits


# ---------------------------------------------------------------------------
# 2.3 Level shifts: binary segmentation on a Poisson mean (monthly totals)
# ---------------------------------------------------------------------------
def _seg_cost(y):
    s, n = y.sum(), len(y)
    return 0.0 if s == 0 else -2 * (s * np.log(s / n) - s)   # -2 log-lik, constants dropped


def change_points(panel, last_year=2023, min_size=12, max_cp=3, penalty=None):
    """Months where the regional monthly total shifts level. BIC-type penalty by default."""
    tot = (panel[panel["year"] <= last_year].groupby("period")["y"].sum().sort_index())
    y = tot.to_numpy(float)
    pen = penalty if penalty is not None else 2 * np.log(len(y))
    cps, segs = [], [(0, len(y))]
    while len(cps) < max_cp:
        best = None
        for a, b in segs:
            base = _seg_cost(y[a:b])
            for k in range(a + min_size, b - min_size + 1):
                gain = base - _seg_cost(y[a:k]) - _seg_cost(y[k:b])
                if gain > pen and (best is None or gain > best[0]):
                    best = (gain, k, a, b)
        if best is None:
            break
        _, k, a, b = best
        cps.append(k)
        segs.remove((a, b))
        segs += [(a, k), (k, b)]
    cps = sorted(cps)
    bounds = [0, *cps, len(y)]
    out = pd.DataFrame({"start": [tot.index[a] for a in bounds[:-1]],
                        "end": [tot.index[b - 1] for b in bounds[1:]],
                        "mean_per_month": [y[a:b].mean().round(2) for a, b in zip(bounds[:-1], bounds[1:])]})
    return out


def add_regime(panel, cps):
    """Regime number for each row from a change_points() table; months after the last
    known segment stay in the last regime (no peeking at future breaks)."""
    p = panel.copy()
    starts = list(cps["start"])
    p["regime"] = sum((p["period"] >= s).astype(int) for s in starts[1:]).astype(str)
    return p


# ---------------------------------------------------------------------------
# 2.2 Rolling-origin validation
# ---------------------------------------------------------------------------
def _naive_ll(train, test, months=None):
    if months is None:
        g = train
    else:
        last = sorted(train["period"].unique())[-months:]
        g = train[train["period"].isin(last)]
    rate = g.groupby("zone")["y"].mean().clip(lower=FLOOR)
    mu = test["zone"].map(rate).fillna(FLOOR).to_numpy()
    return stats.poisson.logpmf(test["y"].to_numpy(), mu)


def rolling_origin(panel, rhs, years=range(2015, 2024), models=None,
                   level_terms=("regime", "trend")):
    """Fit on 2010..t-1, score year t. Adds M5 = NB2 + regime dummy (break points found on
    the training window only) and/or NB2 + linear year trend, plus two naive forecasters."""
    models = models or list(MODELS)
    rows = []
    for t in years:
        tr = panel[panel["year"] < t]
        te = panel[panel["year"] == t]
        if te.empty:
            continue
        specs = [(m, rhs, tr, te) for m in models]
        if "regime" in level_terms:
            cps = change_points(tr, last_year=t - 1)
            if len(cps) > 1:
                specs.append(("M5 NB2+regime", rhs + " + C(regime)",
                              add_regime(tr, cps), add_regime(te, cps)))
        if "trend" in level_terms:
            specs.append(("M5 NB2+trend", rhs + " + I(year - 2016)", tr, te))
        for label, f, a, b in specs:
            name = "M2 NB2" if label.startswith("M5") else label
            try:
                ytr, Xtr = design(a, f)
                res = fit(name, ytr, Xtr)
                ll = obs_ll(name, res, b["y"], design_like(b, Xtr, f))
                ok = np.isfinite(ll).all() and bool(res.mle_retvals.get("converged", True))
                rows.append({"year": t, "model": label, "ll_per_obs": ll.mean() if ok else np.nan})
            except Exception:
                rows.append({"year": t, "model": label, "ll_per_obs": np.nan})
        rows.append({"year": t, "model": "Naive: last 12 months",
                     "ll_per_obs": _naive_ll(tr, te, months=12).mean()})
        rows.append({"year": t, "model": "Naive: all history",
                     "ll_per_obs": _naive_ll(tr, te).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2.4 Between-zone prior: gamma-Poisson empirical Bayes and a Poisson mixture by EM
# ---------------------------------------------------------------------------
def zone_totals(panel, train_end=TRAIN_END):
    tr = panel[panel["year"] <= train_end]
    return tr.groupby("zone")["y"].agg(y="sum", T="size")


def gamma_poisson_eb(y, T):
    """Maximise the negative-binomial marginal likelihood of zone totals for Gamma(a, b)
    (shape a, rate b per month)."""
    y, T = np.asarray(y, float), np.asarray(T, float)

    def nll(p):
        a, b = np.exp(p)
        return -(gammaln(y + a) - gammaln(a) - gammaln(y + 1)
                 + a * np.log(b / (b + T)) + y * np.log(T / (b + T))).sum()

    m = (y / T).mean()
    v = max((y / T).var(), 1e-6)
    start = np.log([max(m * m / v, 0.1), max(m / v, 0.1)])
    r = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    a, b = np.exp(r.x)
    return {"a": a, "b": b, "loglik": -r.fun, "mean_rate": a / b}


def poisson_mixture(y, T, C, n_starts=20, iters=500, seed=0):
    """Finite Poisson mixture on zone totals (rate lam_c per month), fitted by EM."""
    y, T = np.asarray(y, float), np.asarray(T, float)
    rng = np.random.default_rng(seed)
    rates = y / T
    best = None
    for _ in range(n_starts):
        lam = np.sort(rng.choice(rates, C, replace=len(rates) < C)) + 1e-3
        pi = np.full(C, 1 / C)
        for _ in range(iters):
            # E-step: responsibility of class c for zone z
            log_r = np.log(pi) + stats.poisson.logpmf(y[:, None], lam[None, :] * T[:, None])
            r = np.exp(log_r - logsumexp(log_r, axis=1, keepdims=True))
            # M-step
            pi = r.mean(0).clip(1e-12)
            lam = ((r * y[:, None]).sum(0) / (r * T[:, None]).sum(0)).clip(1e-3)
        ll = logsumexp(np.log(pi) + stats.poisson.logpmf(y[:, None], lam[None, :] * T[:, None]), axis=1).sum()
        if best is None or ll > best["loglik"]:
            order = np.argsort(lam)
            best = {"C": C, "pi": pi[order], "lam": lam[order], "loglik": ll,
                    "resp": r[:, order]}
    k = 2 * C - 1
    best["BIC"] = -2 * best["loglik"] + k * np.log(len(y))
    return best


def zone_prior(panel, Cs=(1, 2, 3), strength=6.0, train_end=TRAIN_END):
    """Per-zone Thompson-sampling priors from both methods.
    Returns (zone table, EB fit, mixture BIC table, chosen mixture)."""
    zt = zone_totals(panel, train_end)
    eb = gamma_poisson_eb(zt["y"], zt["T"])
    mixes = [poisson_mixture(zt["y"], zt["T"], C) for C in Cs]
    bic = pd.DataFrame({"C": [m["C"] for m in mixes],
                        "loglik": [round(m["loglik"], 2) for m in mixes],
                        "BIC": [round(m["BIC"], 2) for m in mixes],
                        "rates": [np.round(m["lam"], 3).tolist() for m in mixes],
                        "weights": [np.round(m["pi"], 2).tolist() for m in mixes]})
    mix = min(mixes, key=lambda m: m["BIC"])
    cls = mix["resp"].argmax(1)
    zt = zt.assign(rate=zt["y"] / zt["T"],
                   eb_a=eb["a"], eb_b=eb["b"],
                   mix_class=cls,
                   mix_a=strength * mix["lam"][cls], mix_b=strength)
    return zt.reset_index(), eb, bic, mix


# ---------------------------------------------------------------------------
# 2.5 Rate ratios
# ---------------------------------------------------------------------------
def rate_ratios(res):
    """exp(beta) with 95% intervals; drops alpha and any inflation terms."""
    ci = res.conf_int()
    keep = [c for c in res.params.index if c != "alpha" and not str(c).startswith("inflate")]
    return pd.DataFrame({"RR": np.exp(res.params[keep]),
                         "lo": np.exp(ci.loc[keep, 0]),
                         "hi": np.exp(ci.loc[keep, 1]),
                         "p": res.pvalues[keep]}).round(3)


def hurdle_ratios(res):
    """T3b: odds ratios for "any attack" (logit part) and rate ratios for "how many, given
    at least one" (truncated NB part), with 95% intervals."""
    z = stats.norm.ppf(0.975)
    lg = res.logit
    ci = np.asarray(lg.conf_int())
    occ = pd.DataFrame({"part": "any attack (odds ratio)", "term": res.names,
                        "ratio": np.exp(np.asarray(lg.params)),
                        "lo": np.exp(ci[:, 0]), "hi": np.exp(ci[:, 1]), "p": np.asarray(lg.pvalues)})
    b = res.theta[:-1]
    se = np.sqrt(np.diag(res.cov_count))[:-1]
    cnt = pd.DataFrame({"part": "how many if any (rate ratio)", "term": res.names,
                        "ratio": np.exp(b), "lo": np.exp(b - z * se), "hi": np.exp(b + z * se),
                        "p": 2 * stats.norm.sf(np.abs(b / se))})
    return pd.concat([occ, cnt], ignore_index=True).round(3)


def save_rate_model(res, rhs, path, data, cps=None, kind="nb2"):
    """Store a fitted model for the simulator (Phase 3). kind: "nb2" or "hurdle".
    data: the training rows, used to record the levels of each C(...) factor."""
    import json
    import re
    levels = {c: sorted(map(str, data[c].unique())) for c in re.findall(r"C\((\w+)\)", rhs)}
    out = {"kind": kind, "rhs": rhs, "levels": levels,
           "change_points": [] if cps is None else [str(s) for s in cps["start"]]}
    if kind == "hurdle":
        out["zero_params"] = dict(zip(res.names, map(float, res.logit.params)))
        out["count_params"] = dict(zip(res.names, map(float, res.theta[:-1])))
        out["alpha"] = float(np.exp(res.theta[-1]))
    else:
        p = res.params
        out["count_params"] = {k: float(v) for k, v in p.items() if k != "alpha"}
        out["alpha"] = float(p["alpha"])
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


class RateModel:
    """A saved rate model, ready for the simulator.

        m = RateModel.load(PROC / "rate_model_malacca.json")           # NB2 (main)
        h = RateModel.load(PROC / "rate_model_malacca_hurdle.json")    # hurdle (robustness)
        y = m.draw(rows, rng, theta=theta)       # one attack count per row of `rows`

    `rows` needs the covariate columns used in the model (season, log_lag, dist10, ...)
    and `regime` if the model has one. theta is the latent zone risk (1 = no change): it
    multiplies the NB mean, and for the hurdle it multiplies both the odds of any attack
    and the mean count given one."""

    def __init__(self, spec):
        self.spec = spec
        self.kind = spec["kind"]
        self.alpha = spec["alpha"]

    @classmethod
    def load(cls, path):
        import json
        with open(path) as f:
            return cls(json.load(f))

    def _X(self, rows, names):
        rows = rows.copy()
        for c, lv in self.spec.get("levels", {}).items():      # same dummies as in training
            rows[c] = pd.Categorical(rows[c].astype(str), categories=lv)
        X = patsy.dmatrix(self.spec["rhs"], rows, return_type="dataframe")
        return X.reindex(columns=names, fill_value=0.0).to_numpy()

    def _lin(self, rows, params):
        names = list(params)
        return self._X(rows, names) @ np.array([params[n] for n in names])

    def mean_count(self, rows, theta=1.0):
        """NB2: expected attacks. Hurdle: mean of the untruncated NB in the count part."""
        return np.exp(np.clip(self._lin(rows, self.spec["count_params"]), -30, 30)) * theta

    def p_any(self, rows, theta=1.0):
        """Probability of at least one attack."""
        if self.kind == "hurdle":
            eta = self._lin(rows, self.spec["zero_params"]) + np.log(theta)
            return 1 / (1 + np.exp(-eta))
        mu, n = self.mean_count(rows, theta), 1 / self.alpha
        return 1 - (n / (n + mu)) ** n

    def expected(self, rows, theta=1.0):
        """Expected attacks per row, for either kind."""
        mu = self.mean_count(rows, theta)
        if self.kind == "nb2":
            return mu
        n = 1 / self.alpha
        p0 = (n / (n + mu)) ** n
        return self.p_any(rows, theta) * mu / (1 - p0)

    def draw(self, rows, rng, theta=1.0):
        mu = self.mean_count(rows, theta)
        n = 1 / self.alpha
        q = n / (n + mu)                                  # scipy's nbinom success probability
        if self.kind == "nb2":
            return rng.negative_binomial(n, q)
        any_attack = rng.random(len(mu)) < self.p_any(rows, theta)
        p0 = q ** n                                       # zero-truncated draw by inverse cdf
        u = p0 + rng.random(len(mu)) * (1 - p0)
        k = stats.nbinom.ppf(np.clip(u, 0, 1 - 1e-12), n, q).astype(int)
        return np.where(any_attack, np.maximum(k, 1), 0)


# ---------------------------------------------------------------------------
# Figures A1 and A2
# ---------------------------------------------------------------------------
def plot_rolling(roll, path=None):
    """A1: held-out log-likelihood per zone-month by test year, one panel per region.
    roll needs columns region, year, model, ll_per_obs."""
    import matplotlib.pyplot as plt
    regions = list(dict.fromkeys(roll["region"]))
    bases = ["M1 Poisson", "M2 NB2", "M3 ZINB", "M4 Hurdle NB", "M5 NB2+regime", "M5 NB2+trend",
             "Naive: last 12 months", "Naive: all history"]
    colours = dict(zip(bases, ["#7f7f7f", "#1757ac", "#6aabf1", "#2ca02c", "#c0392b", "#e67e22",
                               "#9467bd", "#8c564b"]))
    fig, axes = plt.subplots(1, len(regions), figsize=(5.4 * len(regions), 4.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, reg in zip(axes, regions):
        d = roll[roll["region"] == reg]
        for m, g in d.groupby("model", sort=False):
            base = m.split(" [")[0]
            ls = "--" if base.startswith("Naive") else (":" if m.endswith("[dist]") else "-")
            ax.plot(g["year"], g["ll_per_obs"], marker="o", ms=3, lw=1.5, ls=ls,
                    color=colours.get(base), label=m)
        ax.set_title(reg, loc="left", fontsize=11)
        ax.set_xlabel("test year")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, frameon=False, loc="lower right")
    axes[0].set_ylabel("held-out log-likelihood per zone-month\n(higher is better)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    return fig


def plot_prior(priors, path=None):
    """A2: empirical zone rates with the gamma-Poisson prior and the mixture class rates.
    priors: {region name: (zone table, eb dict, bic table, mixture dict)} from zone_prior()."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(priors), figsize=(5.2 * len(priors), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (reg, (zt, eb, _, mix)) in zip(axes, priors.items()):
        rates = zt["rate"].to_numpy()
        top = max(rates.max() * 1.15, 1e-3)
        ax.hist(rates, bins=15, range=(0, top), density=True, color="#c9d6e8", edgecolor="white",
                label="zone rates, 2010-21")
        x = np.linspace(1e-4, top, 400)
        ax.plot(x, stats.gamma.pdf(x, eb["a"], scale=1 / eb["b"]), lw=2, color="#1757ac",
                label=f"gamma-Poisson Gamma({eb['a']:.2f}, {eb['b']:.1f})")
        for i, lam in enumerate(mix["lam"]):
            ax.axvline(lam, color="#c0392b", ls="--", lw=1.2,
                       label=f"mixture classes (C = {mix['C']})" if i == 0 else None)
        ax.set_title(reg, loc="left", fontsize=11)
        ax.set_xlabel("attacks per zone-month")
    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    return fig
