"""Phase 4: patrol policies behind one interface, the two rewards, and an episode runner.

Every policy works on R replications at once (arrays R x Z) and has

    reset(info, history, start_period, rng)   history: (R, M, Z) reported counts before month 1
    select(env, K)  -> (R, Z) bool mask, K True per row
    update(out)                                out: the dict returned by Simulator.step

Only the oracle reads the environment's true rates; every other policy uses only `out`
("observed": all attempts in patrolled zones, reported attacks elsewhere) and `patrolled`.

Rewards (guide 4.3):
    "interdiction"      value of a zone = q_z x the rate seen (pooled posterior)
    "attack_reduction"  value = lambda_U - (1 - q) lambda_P, where lambda_U is the undeterred rate
                        (learned from reports in unpatrolled months, exposure rho_hat) and lambda_P
                        the rate while patrolled. Since lambda_P = lambda_U (1 - delta), this equals
                        lambda (delta + q - q delta): attacks prevented.

Usage in 04_policies.ipynb:
    info = zone_info(params, prior_df, panel, rho_hat=0.5)
    res = run(params, info, lambda: ThompsonSampling(reward="interdiction"), scenario, R=50, seed=0)
"""
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

import simulator as sim


# ---------------------------------------------------------------------------
# What a policy knows about the zones
# ---------------------------------------------------------------------------
@dataclass
class ZoneInfo:
    Z: int
    a0: np.ndarray          # prior shape per zone, on the TRUE monthly rate
    b0: np.ndarray          # prior rate per zone (months of exposure)
    a0_mix: np.ndarray      # mixture-class prior (Phase 2 EM), on the true rate
    b0_mix: np.ndarray
    rho_hat: float          # the reporting rate the agency assumes
    q: np.ndarray           # interdiction probability per zone (known to the agency)
    dist10: np.ndarray
    anchored: np.ndarray


def zone_info(params, prior_df, panel, rho_hat, q):
    """Prior from Phase 2 converted to the true-rate scale: a reported rate r = rho * lambda with
    r ~ Gamma(a, b) gives lambda ~ Gamma(a, b * rho)."""
    pr = prior_df.set_index("zone").loc[params.zones]
    dist = panel.groupby("zone")["dist10"].first().reindex(params.zones).to_numpy()
    Z = len(params.zones)
    return ZoneInfo(Z=Z,
                    a0=np.full(Z, float(pr["eb_a"].iloc[0])),
                    b0=np.full(Z, float(pr["eb_b"].iloc[0]) * rho_hat),
                    a0_mix=pr["mix_a"].to_numpy(float), b0_mix=pr["mix_b"].to_numpy(float) * rho_hat,
                    rho_hat=rho_hat, q=np.asarray(q, float),
                    dist10=np.nan_to_num(dist), anchored=np.asarray(params.anchored_share, float))


def top_k(values, K, rng):
    """(R, Z) bool mask of the K largest values per row, ties broken at random."""
    v = values + rng.random(values.shape) * 1e-9
    idx = np.argpartition(-v, K - 1, axis=1)[:, :K]
    mask = np.zeros(values.shape, bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask


# ---------------------------------------------------------------------------
# 4.1 Shared posterior bookkeeping
# ---------------------------------------------------------------------------
class GammaBook:
    """Gamma posteriors per zone from three sources of evidence.
    Patrolled month: attempts seen y with exposure 1. Unpatrolled month: reports y with exposure
    rho_hat (a thinned Poisson count is Poisson(rho * lambda)).
    gamma < 1 discounts old evidence (shrinks towards the prior); window keeps the last w months."""

    def __init__(self, info, R, strength=1.0, prior="eb", gamma=1.0, window=None):
        a0, b0 = (info.a0, info.b0) if prior == "eb" else (info.a0_mix, info.b0_mix)
        self.a0, self.b0 = a0 * strength, b0 * strength
        self.rho_hat, self.gamma, self.window = info.rho_hat, gamma, window
        shape = (R, info.Z)
        self.yU, self.eU, self.yP, self.eP = (np.zeros(shape) for _ in range(4))
        self.buf = deque(maxlen=window) if window else None

    def add(self, observed, patrolled, use_for_P=None):
        """use_for_P: if given (R, Z bool), only those patrolled cells feed the patrolled-rate
        posterior and other patrolled cells are left out entirely (randomised-slot policies)."""
        y = np.asarray(observed, float)
        m = np.asarray(patrolled, bool)
        pm = m if use_for_P is None else (m & np.asarray(use_for_P, bool))
        new = (np.where(m, 0, y), np.where(m, 0, self.rho_hat), np.where(pm, y, 0), pm.astype(float))
        if self.buf is not None:
            self.buf.append(new)
            self.yU, self.eU, self.yP, self.eP = (sum(b[i] for b in self.buf) for i in range(4))
            return
        if self.gamma < 1:
            for arr in (self.yU, self.eU, self.yP, self.eP):
                arr *= self.gamma
        self.yU += new[0]; self.eU += new[1]; self.yP += new[2]; self.eP += new[3]

    def reset_zones(self, which):
        """Forget all evidence for zones where `which` (R, Z) is True."""
        for arr in (self.yU, self.eU, self.yP, self.eP):
            arr[which] = 0.0

    # posteriors
    def pooled(self):
        return self.a0 + self.yU + self.yP, self.b0 + self.eU + self.eP

    def unpatrolled(self):
        return self.a0 + self.yU, self.b0 + self.eU

    def patrolled(self):
        """Rate while patrolled, centred on the unpatrolled rate until patrols say otherwise
        (so a zone never patrolled has delta-hat = 0)."""
        aU, bU = self.unpatrolled()
        return aU / bU * self.b0 + self.yP, self.b0 + self.eP

    def exposure(self):
        return self.eU + self.eP


def zone_value(book, reward, q, draw=None):
    """Value of patrolling each zone under the reward: posterior means, or one draw if rng given."""
    if reward == "interdiction":
        a, b = book.pooled()
        lam = draw.gamma(a, 1 / b) if draw is not None else a / b
        return q * lam
    aU, bU = book.unpatrolled()
    aP, bP = book.patrolled()
    if draw is not None:
        lu, lp = draw.gamma(aU, 1 / bU), draw.gamma(aP, 1 / bP)
    else:
        lu, lp = aU / bU, aP / bP
    return lu - (1 - q) * lp


# ---------------------------------------------------------------------------
# 4.2 Policies
# ---------------------------------------------------------------------------
class Policy:
    name = "policy"
    params = {}

    def reset(self, info, history, start_period, rng):
        self.info, self.rng = info, rng
        self.R, self.Z = history.shape[0], history.shape[2]
        self.t = history.shape[1]
        self.period = pd.Period(start_period, "M") + history.shape[1]
        self.hist = [(pd.Period(start_period, "M") + i, history[:, i, :]) for i in range(history.shape[1])]
        self._init_book()
        if hasattr(self, "book"):
            for _, h in self.hist:
                self.book.add(h, np.zeros_like(h, bool))
        return self

    def _init_book(self):
        pass

    def update(self, out):
        self.t += 1
        self.period = out["period"] + 1
        self.hist.append((out["period"], out["observed"]))
        if hasattr(self, "book"):
            self.book.add(out["observed"], out["patrolled"], out.get("random_slot"))
    def label(self):
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name} ({p})" if p else self.name


class Oracle(Policy):
    """P0: top-K by the true expected value this month under the reward."""
    name = "P0 Oracle"

    def __init__(self, reward="interdiction"):
        self.reward = reward

    def select(self, env, K):
        lam0, d, q = env.base_rate(), env.delta, env.q
        v = q * lam0 * (1 - d) if self.reward == "interdiction" else lam0 * (d + q - q * d)
        return top_k(v, K, self.rng)


class NoPatrol(Policy):
    name = "No patrols"

    def select(self, env, K):
        return np.zeros((self.R, self.Z), bool)


class RandomPatrol(Policy):
    name = "Random"

    def select(self, env, K):
        return top_k(self.rng.random((self.R, self.Z)), K, self.rng)


class StaticHotspot(Policy):
    """P1: top-K by last calendar year's observed counts, re-chosen each January."""
    name = "P1 Static hotspot"

    def select(self, env, K):
        if not hasattr(self, "mask") or self.period.month == 1:
            last = self.period.year - 1
            c = sum(h for p, h in self.hist if p.year == last)
            if np.isscalar(c):                                   # no full year yet: use all history
                c = sum(h for _, h in self.hist)
            self.mask = top_k(np.asarray(c, float), K, self.rng)
        return self.mask


class RollingHotspot(Policy):
    """P1b: top-K by the last 12 months' observed counts."""
    name = "P1b Rolling hotspot"

    def select(self, env, K):
        c = sum(h for _, h in self.hist[-12:])
        return top_k(np.asarray(c, float), K, self.rng)


class EpsGreedy(Policy):
    """P2: top-K by posterior mean; with probability eps one slot goes to a random other zone."""
    name = "P2 eps-greedy"

    def __init__(self, eps=0.1, reward="interdiction"):
        self.eps, self.reward, self.params = eps, reward, {"eps": eps}

    def _init_book(self):
        self.book = GammaBook(self.info, self.R)

    def select(self, env, K):
        v = zone_value(self.book, self.reward, self.info.q)
        mask = top_k(v, K, self.rng)
        explore = self.rng.random(self.R) < self.eps
        if explore.any():
            vv = np.where(mask, v, np.inf)
            worst = np.argmin(vv, axis=1)                         # weakest chosen zone
            other = top_k(np.where(mask, -np.inf, self.rng.random(v.shape)), 1, self.rng).argmax(1)
            r = np.where(explore)[0]
            mask[r, worst[r]] = False
            mask[r, other[r]] = True
        return mask


class CUCB(Policy):
    """P3: combinatorial UCB, index = mean + c sqrt(m 2 log t / n). The bonus is scaled by
    sqrt(m) (m = max(mean, prior mean)) because a Poisson count's variance equals its mean."""
    name = "P3 CUCB"

    def __init__(self, c=1.0, reward="interdiction", window=None):
        self.c, self.reward, self.window = c, reward, window
        self.params = {"c": c} if window is None else {"w": window, "c": c}

    def _init_book(self):
        self.book = GammaBook(self.info, self.R, window=self.window)

    def select(self, env, K):
        m = zone_value(self.book, self.reward, self.info.q)
        n = self.book.exposure() + 1.0
        scale = np.maximum(np.abs(m), self.info.q * self.info.a0 / self.info.b0)
        t = max(self.t, 2)
        return top_k(m + self.c * np.sqrt(scale * 2 * np.log(t) / n), K, self.rng)


class SlidingWindowUCB(CUCB):
    """P6: CUCB on the last w months only."""
    name = "P6 Sliding-window UCB"

    def __init__(self, window=12, c=1.0, reward="interdiction"):
        super().__init__(c=c, reward=reward, window=window)


class ThompsonSampling(Policy):
    """P4: draw each zone's rate from its Gamma posterior; patrol the top-K draws."""
    name = "P4 Thompson sampling"

    def __init__(self, strength=1.0, prior="eb", reward="interdiction", gamma=1.0):
        self.strength, self.prior, self.reward, self.gamma = strength, prior, reward, gamma
        self.params = {"strength": strength} if prior == "eb" else {"strength": strength, "prior": prior}

    def _init_book(self):
        self.book = GammaBook(self.info, self.R, self.strength, self.prior, gamma=self.gamma)

    def select(self, env, K):
        return top_k(zone_value(self.book, self.reward, self.info.q, draw=self.rng), K, self.rng)


class DiscountedTS(ThompsonSampling):
    """P5: Thompson sampling that shrinks the evidence towards the prior by gamma each month."""
    name = "P5 Discounted TS"

    def __init__(self, gamma=0.95, strength=1.0, reward="interdiction"):
        super().__init__(strength=strength, reward=reward, gamma=gamma)
        self.params = {"gamma": gamma}


class ChangePointTS(ThompsonSampling):
    """P7: Thompson sampling that resets a zone to its prior when the last `window` months fall
    outside the `level` posterior predictive interval built from the months before them."""
    name = "P7 Change-point TS"

    def __init__(self, level=0.99, window=3, strength=1.0, reward="interdiction"):
        super().__init__(strength=strength, reward=reward)
        self.level, self.window = level, window
        self.params = {"level": level, "window": window}

    def _init_book(self):
        super()._init_book()
        self.recent = deque(maxlen=self.window)
        self.resets = 0

    def update(self, out):
        super().update(out)
        y = np.asarray(out["observed"], float)
        e = np.where(out["patrolled"], 1.0, self.info.rho_hat)
        self.recent.append((y, e))
        if len(self.recent) < self.window:
            return
        Y3 = sum(r[0] for r in self.recent)
        E3 = sum(r[1] for r in self.recent)
        a, b = self.book.pooled()
        a, b = np.maximum(a - Y3, 1e-6), np.maximum(b - E3, 1e-6)    # posterior before them
        p = b / (b + E3)
        lo = stats.nbinom.cdf(Y3, a, p)
        hi = stats.nbinom.sf(Y3 - 1, a, p)
        tail = (1 - self.level) / 2
        out_of_band = (lo < tail) | (hi < tail)
        if out_of_band.any():
            self.book.reset_zones(out_of_band)
            self.resets += int(out_of_band.sum())
            self.recent.clear()


class GLMUCB(Policy):
    """P8: Poisson GLM on context, refitted monthly (Newton/IRLS, batched over replications),
    with offset log(rho_hat) for reports and a small ridge penalty.
    Context: intercept, month sine and cosine, log(1 + last month's observed count), distance to
    coast (10 km), anchored share. Index = exp(x'theta + c sqrt(x' H^-1 x)).
    Under attack reduction the GLM adds 1[patrolled] and 1[patrolled] x anchored share; then
    delta-hat = 1 - exp(g0 + g1 anchored) and value = lambda-hat (delta + q - q delta)."""
    name = "P8 GLM-UCB"

    def __init__(self, c=1.0, reward="interdiction", ridge=1.0, newton_steps=2):
        self.c, self.reward, self.ridge, self.steps = c, reward, ridge, newton_steps
        self.params = {"c": c}

    def _x(self, period, last_obs, patrolled=None):
        R, Z = last_obs.shape
        ang = 2 * np.pi * (period.month - 1) / 12
        cols = [np.ones((R, Z)), np.full((R, Z), np.sin(ang)), np.full((R, Z), np.cos(ang)),
                np.log1p(last_obs), np.broadcast_to(self.info.dist10, (R, Z)),
                np.broadcast_to(self.info.anchored, (R, Z))]
        if self.reward == "attack_reduction":
            pt = np.zeros((R, Z)) if patrolled is None else patrolled.astype(float)
            cols += [pt, pt * self.info.anchored]
        return np.stack(cols, axis=-1)                               # (R, Z, p)

    def reset(self, info, history, start_period, rng):
        super().reset(info, history, start_period, rng)
        p = 8 if self.reward == "attack_reduction" else 6
        self.theta = np.zeros((self.R, p))
        self.theta[:, 0] = np.log(np.mean(info.a0 / info.b0))
        self.X, self.y, self.off = [], [], []
        prev = np.zeros((self.R, self.Z))
        for per, h in self.hist:                                     # warm start: reports only
            self._add_rows(per, prev, h, np.zeros_like(h, bool))
            prev = h
        self.last = prev
        self._fit(steps=8)
        return self

    def _add_rows(self, period, prev_obs, obs, patrolled):
        self.X.append(self._x(period, prev_obs, patrolled))
        self.y.append(np.asarray(obs, float))
        self.off.append(np.where(patrolled, 0.0, np.log(self.info.rho_hat)))

    def _fit(self, steps):
        X = np.concatenate(self.X, axis=1)                           # (R, N, p)
        y = np.concatenate(self.y, axis=1)
        off = np.concatenate(self.off, axis=1)
        I = np.eye(X.shape[2]) * self.ridge
        for _ in range(steps):
            mu = np.exp(np.clip(np.einsum("rnp,rp->rn", X, self.theta) + off, -30, 20))
            g = np.einsum("rnp,rn->rp", X, y - mu) - self.ridge * self.theta
            H = np.einsum("rnp,rn,rnq->rpq", X, mu, X) + I
            self.theta = self.theta + np.linalg.solve(H, g[..., None])[..., 0]
        mu = np.exp(np.clip(np.einsum("rnp,rp->rn", X, self.theta) + off, -30, 20))
        self.Hinv = np.linalg.inv(np.einsum("rnp,rn,rnq->rpq", X, mu, X) + I)

    def select(self, env, K):
        x0 = self._x(self.period, self.last)                         # patrol = 0
        eta = np.einsum("rzp,rp->rz", x0, self.theta)
        se = np.sqrt(np.maximum(np.einsum("rzp,rpq,rzq->rz", x0, self.Hinv, x0), 0))
        lam = np.exp(np.clip(eta + self.c * se, -30, 20))
        q = self.info.q
        if self.reward == "interdiction":
            return top_k(q * lam, K, self.rng)
        g0, g1 = self.theta[:, 6:7], self.theta[:, 7:8]
        d = np.clip(1 - np.exp(g0 + g1 * self.info.anchored), 0, 0.95)
        return top_k(lam * (d + q - q * d), K, self.rng)

    def update(self, out):
        super().update(out)
        self._add_rows(out["period"], self.last, out["observed"], out["patrolled"])
        self.last = np.asarray(out["observed"], float)
        self._fit(self.steps)

class GLMUCBZoneFE(GLMUCB):
    """P8 with zone fixed effects: one intercept per zone instead of a common intercept,
    distance and anchored share, so the patrol effect is estimated by comparing each zone's
    patrolled months with its own unpatrolled months. Context: zone dummies, month sine and
    cosine, log(1 + last month's count) [+ patrolled, patrolled x anchored share].
    The ridge shrinks zone effects towards the prior mean rate, not towards zero."""
    name = "P8z GLM-UCB zone FE"

    def _x(self, period, last_obs, patrolled=None):
        R, Z = last_obs.shape
        ang = 2 * np.pi * (period.month - 1) / 12
        cols = [np.full((R, Z), np.sin(ang)), np.full((R, Z), np.cos(ang)), np.log1p(last_obs)]
        if self.reward == "attack_reduction":
            pt = np.zeros((R, Z)) if patrolled is None else patrolled.astype(float)
            cols += [pt, pt * self.info.anchored]
        return np.concatenate([np.broadcast_to(np.eye(Z), (R, Z, Z)), np.stack(cols, -1)], axis=-1)

    def reset(self, info, history, start_period, rng):
        Policy.reset(self, info, history, start_period, rng)
        k = 5 if self.reward == "attack_reduction" else 3
        p = self.Z + k
        self.theta0 = np.zeros((self.R, p))
        self.theta0[:, :self.Z] = np.log(info.a0 / info.b0)
        self.theta = self.theta0.copy()
        rows = (len(self.hist) + 240) * self.Z                 # room for warm start + horizon
        self.Xb = np.zeros((self.R, rows, p)); self.yb = np.zeros((self.R, rows)); self.ob = np.zeros((self.R, rows))
        self.n = 0
        prev = np.zeros((self.R, self.Z))
        for per, h in self.hist:
            self._add_rows(per, prev, h, np.zeros_like(h, bool))
            prev = h
        self.last = prev
        self._fit(steps=8)
        return self

    def _add_rows(self, period, prev_obs, obs, patrolled):
        a, b = self.n, self.n + self.Z
        self.Xb[:, a:b] = self._x(period, prev_obs, patrolled)
        self.yb[:, a:b] = obs
        self.ob[:, a:b] = np.where(patrolled, 0.0, np.log(self.info.rho_hat))
        self.n = b

    def _fit(self, steps):
        X, y, off = self.Xb[:, :self.n], self.yb[:, :self.n], self.ob[:, :self.n]
        Xt = X.transpose(0, 2, 1)
        I = np.eye(X.shape[2]) * self.ridge
        for _ in range(steps):
            mu = np.exp(np.clip((X @ self.theta[..., None])[..., 0] + off, -30, 20))
            g = (Xt @ (y - mu)[..., None])[..., 0] - self.ridge * (self.theta - self.theta0)
            H = (Xt * mu[:, None, :]) @ X + I
            self.theta = self.theta + np.linalg.solve(H, g[..., None])[..., 0]
        mu = np.exp(np.clip((X @ self.theta[..., None])[..., 0] + off, -30, 20))
        self.Hinv = np.linalg.inv((Xt * mu[:, None, :]) @ X + I)

    def select(self, env, K):
        x0 = self._x(self.period, self.last)
        eta = np.einsum("rzp,rp->rz", x0, self.theta)
        se = np.sqrt(np.maximum(np.einsum("rzp,rpq,rzq->rz", x0, self.Hinv, x0), 0))
        lam = np.exp(np.clip(eta + self.c * se, -30, 20))
        q = self.info.q
        if self.reward == "interdiction":
            return top_k(q * lam, K, self.rng)
        g0, g1 = self.theta[:, -2:-1], self.theta[:, -1:]
        d = np.clip(1 - np.exp(g0 + g1 * self.info.anchored), 0, 0.95)
        return top_k(lam * (d + q - q * d), K, self.rng)


class RandomisedSlot(Policy):
    """Wrap a policy so that one of its K slots goes to a zone chosen at random among the rest.
    The base policy learns from every month; with a GammaBook, only the random-slot patrols feed
    the patrolled-rate posterior, so delta is learned from patrols whose timing is random.
    Intended for reward = "attack_reduction"."""

    def __init__(self, base, n_random=1):
        self.base, self.n_random = base, n_random
        self.name = f"{base.name} + random slot"
        self.params = dict(getattr(base, "params", {}))

    def reset(self, info, history, start_period, rng):
        self.base.reset(info, history, start_period, rng)
        self.rng, self.R, self.Z = rng, history.shape[0], history.shape[2]
        return self

    def select(self, env, K):
        m = self.base.select(env, K - self.n_random)
        r = top_k(np.where(m, -np.inf, self.rng.random(m.shape)), self.n_random, self.rng)
        self.rand_mask = r
        return m | r

    def update(self, out):
        self.base.update({**out, "random_slot": self.rand_mask})
# ---------------------------------------------------------------------------
# Running an episode
# ---------------------------------------------------------------------------
SCENARIO_DEFAULTS = {"rho": 0.5, "rho_hat": None, "q_mode": "uniform", "uniform_q": 0.5,
                     "median_q": 0.5, "delta_bar": 0.0, "psi": 0.0, "h_source": "anchored_share",
                     "draw": "nb2", "sigma": None, "p_jump": None, "start": "2013-01"}


def make_env(params, scenario, R, seed):
    s = {**SCENARIO_DEFAULTS, **scenario}
    prm = params
    if s["sigma"] is not None or s["p_jump"] is not None:
        prm = replace(params, sigma=params.sigma if s["sigma"] is None else s["sigma"],
                      p_jump=params.p_jump if s["p_jump"] is None else s["p_jump"])
    return sim.Simulator(prm, R=R, seed=seed, rho=s["rho"], q_mode=s["q_mode"],
                         uniform_q=s["uniform_q"], median_q=s["median_q"], delta_bar=s["delta_bar"],
                         psi=s["psi"], h_source=s["h_source"], start=s["start"], draw=s["draw"])


def run(params, prior_df, panel, make_policy, scenario, R=50, seed=0, K=3, months=120, warm=12):
    """One policy on one scenario. Returns a dict of (R, months) arrays: prevented, exp_prevented,
    interdictions, attacks, exp_actual, exp_nopatrol; plus the policy object."""
    s = {**SCENARIO_DEFAULTS, **scenario}
    env = make_env(params, s, R, seed)
    rho_hat = s["rho"] if s["rho_hat"] is None else s["rho_hat"]
    info = zone_info(params, prior_df, panel, rho_hat, env.q)
    hist = env.warm_start(warm)
    pol = make_policy()
    pol.reset(info, hist, s["start"], np.random.default_rng([seed, 2]))
    keys = ["prevented", "exp_prevented", "interdictions", "attacks", "exp_actual", "exp_nopatrol"]
    rec = {k: np.zeros((R, months)) for k in keys}
    for t in range(months):
        mask = pol.select(env, K)
        out = env.step(mask)
        pol.update(out)
        for k in keys:
            v = out[k]
            rec[k][:, t] = v.sum(1) if np.ndim(v) == 2 else v
    rec["policy"] = pol
    return rec


def summarise(rec):
    """Per-replication totals over the horizon."""
    return {k: rec[k].sum(1) for k in ["prevented", "exp_prevented", "interdictions", "attacks"]}
