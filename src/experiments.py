"""Phase 5: experiments E1-E7 on top of simulator_old.py and policies.py.

Usage in 05_experiments.ipynb:
    ex.run_policy(params, prior, panel, ex.make_policy("P4", TUNED, CFG), scenario, R=300, seed=1000)
    ex.gain_ci(policy_totals, baseline_totals)        # paired % gain with a bootstrap 95% interval
"""
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import policies as pol
import simulator as sim

LEARNERS = ["P2", "P3", "P4", "P5", "P6", "P7", "P8"]
POLICY_LABELS = {"P0": "P0 Oracle", "P1": "P1 Static hotspot", "P1b": "P1b Rolling hotspot",
                 "P2": "P2 eps-greedy", "P3": "P3 CUCB", "P4": "P4 Thompson sampling",
                 "P5": "P5 Discounted TS", "P6": "P6 Sliding-window UCB", "P7": "P7 Change-point TS",
                 "P8": "P8 GLM-UCB", "P8z": "P8z GLM-UCB zone FE", "Random": "Random"}


# ---------------------------------------------------------------------------
# Policies by name, with the frozen Phase 4 settings
# ---------------------------------------------------------------------------
def make_policy(name, tuned, cfg, reward="interdiction", **over):
    """Factory (no arguments) for policy `name` with its tuned settings; `over` overrides them."""
    t = {**tuned.get(name, {}), **over}
    cp = cfg["policies"]["changepoint_ts"]
    if name == "P0":
        return lambda: pol.Oracle(reward=reward)
    if name == "P1":
        return lambda: pol.StaticHotspot()
    if name == "P1b":
        return lambda: pol.RollingHotspot()
    if name == "P2":
        return lambda: pol.EpsGreedy(eps=t.get("eps", 0.1), reward=reward)
    if name == "P3":
        return lambda: pol.CUCB(c=t.get("c", 1.0), reward=reward)
    if name == "P4":
        return lambda: pol.ThompsonSampling(strength=t.get("strength", 1.0), prior=t.get("prior", "eb"),
                                            reward=reward)
    if name == "P5":
        return lambda: pol.DiscountedTS(gamma=t.get("gamma", 0.95), reward=reward)
    if name == "P6":
        return lambda: pol.SlidingWindowUCB(window=t.get("window_months", 12), c=t.get("c", 1.0), reward=reward)
    if name == "P7":
        return lambda: pol.ChangePointTS(level=t.get("level", cp["predictive_interval"]),
                                         window=cp["window_months"], reward=reward)
    if name == "P8":
        return lambda: pol.GLMUCB(c=t.get("c", 1.0), reward=reward)
    if name == "P8z":
        return lambda: pol.GLMUCBZoneFE(c=tuned.get("P8", {}).get("c", 1.0), reward=reward)
    if name == "Random":
        return lambda: pol.RandomPatrol()
    raise ValueError(name)


# ---------------------------------------------------------------------------
# One episode, recording everything the experiments need
# ---------------------------------------------------------------------------
def run_episode(env, info, policy, K, months, warm, start, seed):
    hist = env.warm_start(warm)
    policy.reset(info, hist, start, np.random.default_rng([seed, 2]))
    R, Z = hist.shape[0], hist.shape[2]
    keys = ["exp_prevented", "prevented", "interdictions", "attacks", "exp_nopatrol"]
    rec = {k: np.zeros((R, months), np.float32) for k in keys}
    rec["jump"] = np.zeros((R, months), bool)
    rec["patrol_counts"] = np.zeros((R, Z), np.int32)
    num, den = np.zeros(R), np.zeros(R)
    prev_mask = prev_obs = None
    for t in range(months):
        mask = policy.select(env, K)
        out = env.step(mask)
        policy.update(out)
        for k in keys:
            v = out[k]
            rec[k][:, t] = v.sum(1) if np.ndim(v) == 2 else v
        if "jump_after" in out and t + 1 < months:
            rec["jump"][:, t + 1] = out["jump_after"]          # jump takes effect next month
        rec["patrol_counts"] += mask
        if prev_mask is not None:                              # leaving a zone after a quiet patrol
            quiet = prev_mask & (prev_obs == 0)
            den += quiet.sum(1)
            num += (quiet & ~mask).sum(1)
        prev_mask, prev_obs = mask, out["observed"]
    rec["abandon_rate"] = np.divide(num, den, out=np.full(R, np.nan), where=den > 0)
    return rec


def run_policy(params, prior, panel, make, scenario, R, seed, K=3, months=120, warm=12, env=None):
    """Run one policy; scenario keys as policies.SCENARIO_DEFAULTS. Pass env for the replay."""
    s = {**pol.SCENARIO_DEFAULTS, **scenario}
    env = env if env is not None else pol.make_env(params, s, R, seed)
    rho_hat = s["rho"] if s["rho_hat"] is None else s["rho_hat"]
    info = pol.zone_info(params, prior, panel, rho_hat, env.q)
    return run_episode(env, info, make(), K, months, warm, s["start"], seed)


def cached(path, fn, rerun=False):
    """Run fn() and pickle the result, or load it if it was saved before."""
    path = Path(path)
    if path.exists() and not rerun:
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    print(f"  saved {path.name} ({time.time() - t0:.0f} s)")
    return out


# ---------------------------------------------------------------------------
# Paired comparisons
# ---------------------------------------------------------------------------
def gain_ci(p, b, n_boot=2000, seed=0):
    """Paired % gain of totals p over b (same seeds), as a ratio of means, with a bootstrap
    95% interval over replications."""
    p, b = np.asarray(p, float), np.asarray(b, float)
    point = (p.mean() / b.mean() - 1) * 100
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p), size=(n_boot, len(p)))
    boots = (p[idx].mean(1) / b[idx].mean(1) - 1) * 100
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def fmt_ci(t):
    return f"{t[0]:+.1f}% [{t[1]:+.1f}, {t[2]:+.1f}]"


def per_year(rec, key="exp_prevented"):
    return rec[key].sum(1) / (rec[key].shape[1] / 12)


def cumulative_regret(oracle, rec):
    return np.cumsum(oracle["exp_prevented"] - rec["exp_prevented"], axis=1)


def months_since_jump(jump):
    """(R, T) months since the most recent reshuffle (NaN before the first)."""
    R, T = jump.shape
    out = np.full((R, T), np.nan)
    last = np.full(R, np.nan)
    for t in range(T):
        last = np.where(jump[:, t], t, last)
        out[:, t] = t - last
    return out


def vessel_equivalence(p1b_by_K, best, K, n_boot=2000, seed=0):
    """Fleet size K* at which P1b matches the best learner at K (linear interpolation of mean
    attacks prevented), with a bootstrap 95% interval. Returns (K*, lo, hi, note)."""
    Ks = sorted(p1b_by_K)
    def kstar(idx):
        curve = np.array([p1b_by_K[k][idx].mean() for k in Ks])
        target = best[idx].mean()
        if target <= curve[0]:
            return float(Ks[0])
        if target > curve[-1]:
            return np.inf
        return float(np.interp(target, curve, Ks))           # curve rises with K
    n = len(best)
    point = kstar(np.arange(n))
    rng = np.random.default_rng(seed)
    boots = np.array([kstar(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    note = f"more than {Ks[-1] - K} extra vessels" if not np.isfinite(point) else ""
    return point, lo, hi, note


# ---------------------------------------------------------------------------
# E5: a generic region
# ---------------------------------------------------------------------------
def generic_params(base, sparsity, sigma, p_jump, side=5, shape=1.3, seed=7):
    """side x side zones with Gamma(shape) heterogeneity scaled to `sparsity` reported attacks
    per zone-month; lag coefficient and alpha from `base`; flat season, no regimes."""
    zones = [f"{r}_{c}" for r in range(side) for c in range(side)]
    th = np.random.default_rng(seed).gamma(shape, 1.0, len(zones))
    th = th / th.mean() * sparsity
    rc = np.array([[r, c] for r in range(side) for c in range(side)])
    adj = (np.abs(rc[:, None] - rc[None]).max(2) == 1).astype(int)
    return sim.SimParams(region="Generic", zones=zones, theta0=list(map(float, th)),
                         prior_a=shape, prior_b=shape / sparsity, beta_lag=base.beta_lag,
                         alpha=base.alpha, lag_cap=base.lag_cap, lag_norm=1.0, season_mult=[1.0] * 12,
                         sea_area=[1.0] * len(zones), anchored_share=[0.0] * len(zones),
                         adjacency=adj.tolist(), phi=base.phi, sigma=sigma, p_jump=p_jump)


def calibrate_lag_norm(params, reps=50, months=60, seed=0, iters=3):
    """Set lag_norm so that the long-run mean rate stays at theta (reported scale, rho = 1)."""
    p = params
    for _ in range(iters):
        env = sim.Simulator(p, R=reps, seed=seed, rho=1.0, start="2013-01")
        vals = []
        for t in range(months):
            env.step()
            if t >= 12:
                vals.append(np.exp(p.beta_lag * np.log1p(np.minimum(env.lag, p.lag_cap))).mean())
        p = replace(p, lag_norm=float(np.mean(vals)))
    return p


def generic_tables(params):
    zones = params.zones
    prior = pd.DataFrame({"zone": zones, "eb_a": params.prior_a, "eb_b": params.prior_b,
                          "mix_a": params.prior_a, "mix_b": params.prior_b})
    panel = pd.DataFrame({"zone": zones, "dist10": 0.0})
    return prior, panel


# ---------------------------------------------------------------------------
# E7: historical replay
# ---------------------------------------------------------------------------
class ReplayEnv:
    """The actual zone-month counts as the truth, no deterrence. Patrolled zones see the actual
    count; unpatrolled zones see Binomial(actual, rho), one thinning draw per replication."""

    def __init__(self, panel, zones, R, seed, rho=0.5, q=0.5, start="2013-01"):
        p = panel.copy()
        p["period"] = sim.to_period(p["period"])
        self.Y = p.pivot_table(index="period", columns="zone", values="y", aggfunc="sum").reindex(columns=zones).fillna(0)
        self.R, self.Z, self.rho = R, len(zones), rho
        self.q = np.full(self.Z, q)
        self.delta = np.zeros(self.Z)
        self.rng = np.random.default_rng(seed)
        self.period = pd.Period(start, "M")

    def _actual(self):
        return np.tile(self.Y.loc[self.period].to_numpy(float), (self.R, 1))

    def base_rate(self):
        return self._actual()                  # the oracle sees the actual count

    def step(self, mask=None):
        mask = np.zeros((self.R, self.Z), bool) if mask is None else np.asarray(mask, bool)
        A = self._actual().astype(int)
        reported = self.rng.binomial(A, self.rho)
        inter = np.where(mask, self.rng.binomial(A, self.q[None, :].repeat(self.R, 0)), 0)
        out = {"period": self.period, "patrolled": mask, "observed": np.where(mask, A, reported),
               "reported": reported, "attacks": A, "interdictions": inter,
               "exp_actual": A.sum(1).astype(float), "exp_nopatrol": A.sum(1).astype(float),
               "prevented": inter.sum(1).astype(float),
               "exp_prevented": (A * self.q * mask).sum(1)}
        self.period += 1
        return out

    def warm_start(self, months=12):
        return np.stack([self.step()["reported"] for _ in range(months)], axis=1)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
COLOURS = {"P1": "#7f7f7f", "P1b": "#2b2b2b", "P4": "#6aabf1", "P5": "#1757ac", "P6": "#e67e22",
           "P8": "#c0392b", "P8z": "#8e44ad", "P2": "#2ca02c", "P3": "#9467bd", "P7": "#8c564b"}


def _save(fig, path):
    if path:
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")


def plot_regret(E1, names, show, path=None):
    """F2: cumulative regret vs the oracle, median and 90% band, one panel per region."""
    import matplotlib.pyplot as plt
    regs = list(E1)
    fig, axes = plt.subplots(1, len(regs), figsize=(5.2 * len(regs), 4.0))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, regs):
        o = E1[k]["P0"]
        x = np.arange(1, o["exp_prevented"].shape[1] + 1)
        for p in show:
            cr = cumulative_regret(o, E1[k][p])
            med, lo, hi = np.percentile(cr, [50, 5, 95], axis=0)
            ax.plot(x, med, color=COLOURS.get(p), lw=1.8, label=POLICY_LABELS[p])
            ax.fill_between(x, lo, hi, color=COLOURS.get(p), alpha=0.12, lw=0)
        ax.set_title(names[k], loc="left", fontsize=11)
        ax.set_xlabel("month")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cumulative regret vs oracle\n(expected attacks prevented)")
    axes[-1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_vessels(E2, names, K, path=None):
    """F3: attacks prevented per year against fleet size for P1b, with the best learner at K."""
    import matplotlib.pyplot as plt
    regs = list(E2)
    fig, axes = plt.subplots(1, len(regs), figsize=(4.6 * len(regs), 3.8))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, regs):
        d = E2[k]
        Ks = sorted(d["p1b"])
        m = [d["p1b"][kk].mean() for kk in Ks]
        lo = [np.percentile(d["p1b"][kk], 5) for kk in Ks]
        hi = [np.percentile(d["p1b"][kk], 95) for kk in Ks]
        ax.errorbar(Ks, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="o-", color="#2b2b2b",
                    capsize=3, label="P1b rolling hotspot")
        ax.axhline(d["best"].mean(), color="#c0392b", lw=2, label=f"{POLICY_LABELS[d['best_name']]}, K = {K}")
        ks = d["kstar"]
        if np.isfinite(ks[0]):
            ax.axvline(ks[0], color="#c0392b", ls=":", lw=1.2)
        ax.set_title(names[k], loc="left", fontsize=11)
        ax.set_xlabel("vessels (K)")
        ax.set_xticks(Ks)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("expected attacks prevented per year")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_event(ev, names, path=None):
    """A5: paired gain of the best learner over P1b by months since the last reshuffle."""
    import matplotlib.pyplot as plt
    regs = list(ev)
    fig, axes = plt.subplots(1, len(regs), figsize=(4.8 * len(regs), 3.6))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, regs):
        d = ev[k]
        ax.axhline(0, color="#999999", lw=1)
        ax.plot(d["months"], d["mean"], "o-", color="#1757ac", ms=3)
        ax.fill_between(d["months"], d["lo"], d["hi"], color="#1757ac", alpha=0.15, lw=0)
        ax.set_title(f"{names[k]} ({d['n_jumps']} reshuffles)", loc="left", fontsize=11)
        ax.set_xlabel("months since last reshuffle")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("gain over P1b\n(expected attacks prevented per month)")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_rewards(t, names, region_keys, policy, psi=0.0, path=None):
    """F4: attacks prevented per year by delta-bar for the two rewards, grouped bars."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(region_keys), figsize=(4.4 * len(region_keys), 3.6))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, region_keys):
        d = t[(t["region"] == names[k]) & (t["policy"] == policy) & (t["psi"] == psi)]
        dbs = sorted(d["delta_bar"].unique())
        w = 0.38
        for i, (rw, col) in enumerate([("interdiction", "#9dc8f7"), ("attack_reduction", "#1757ac")]):
            v = d[d["reward"] == rw].set_index("delta_bar").reindex(dbs)
            ax.bar(np.arange(len(dbs)) + (i - 0.5) * w, v["prevented_per_year"], w, color=col,
                   yerr=v["prevented_se"] * 1.96, capsize=2, label=rw.replace("_", " "))
        ax.set_xticks(np.arange(len(dbs)))
        ax.set_xticklabels([f"δ̄ = {x}" for x in dbs])
        ax.set_title(names[k], loc="left", fontsize=11)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel(f"attacks prevented per year\n{POLICY_LABELS.get(policy, policy)}")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_heatmap(gain, sparsities, drift_labels, points=None, path=None):
    """F5: % gain of the best learner over P1b across sparsity (x) and drift (y), with real
    region-periods overlaid. points: DataFrame with x, y (grid coordinates), label."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    lim = max(abs(np.nanmin(gain)), abs(np.nanmax(gain)), 1)
    im = ax.imshow(gain, origin="lower", cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(gain.shape[0]):
        for j in range(gain.shape[1]):
            ax.text(j, i, f"{gain[i, j]:+.0f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(gain[i, j]) > 0.6 * lim else "#191919")
    ax.set_xticks(range(len(sparsities)))
    ax.set_xticklabels([f"{s:.2f}" for s in sparsities])
    ax.set_yticks(range(len(drift_labels)))
    ax.set_yticklabels(drift_labels)
    ax.set_xlabel("sparsity: reported attacks per zone-month")
    ax.set_ylabel("drift level (hotspot score at sparsity 0.2)")
    if points is not None and len(points):
        mk = {"Malacca-Singapore": "o", "Gulf of Guinea": "s", "Aden-Somali": "^"}
        for reg, g in points.groupby("region"):
            ax.plot(g["x"], g["y"], "-", color="#191919", lw=0.8, alpha=0.6)
            ax.scatter(g["x"], g["y"], marker=mk.get(reg, "o"), s=40, facecolor="white",
                       edgecolor="#191919", zorder=3, label=reg)
            for _, r in g.iloc[[0, -1]].iterrows():
                ax.annotate(r["label"], (r["x"], r["y"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_ylim(-0.5, len(drift_labels) - 0.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("% gain over P1b")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_replay(byyear, names, path=None):
    """F6: replay gain of the best learner over P1b by calendar year, one panel per region."""
    import matplotlib.pyplot as plt
    regs = list(byyear)
    fig, axes = plt.subplots(1, len(regs), figsize=(4.8 * len(regs), 3.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, regs):
        d = byyear[k]
        ax.axhline(0, color="#999999", lw=1)
        ax.bar(d.index, d["gain"], color=np.where(d["gain"] >= 0, "#1757ac", "#c0392b"))
        ax.set_title(names[k], loc="left", fontsize=11)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("replay gain over P1b\n(expected interdictions per year)")
    fig.tight_layout()
    _save(fig, path)
    return fig
