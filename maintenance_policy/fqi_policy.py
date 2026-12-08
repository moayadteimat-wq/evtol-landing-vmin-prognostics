"""
fqi_policy.py — Offline fitted Q-iteration (batch RL) for the forecast-driven retirement problem.

Why not online PPO: retiring is a one-shot terminal action whose cost early in a cell's life is
hundreds of missions. Any exploration that samples 'retire' early is punished so hard that the
policy gradient collapses to 'never retire' before it ever samples a retirement near failure
(observed in all 44 quick-run folds). The problem is an optimal-stopping problem with fully
known trajectories, so it is solved offline: for every logged state we know the exact return
of stopping now and can bootstrap the value of continuing — fitted Q-iteration (Ernst et al.,
2005) with a gradient-boosted Q-function.

Q(s, retire)   = r_retire(s)                           (terminal)
Q(s, continue) = r_step + gamma * max_a Q(s', a)       (terminal at failure / end of record)
Policy: retire iff Q(s, retire) >= Q(s, continue) - margin.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from forecast_env import ForecastReplayEnv, VTH, SCALE


def build_transitions(cells: dict, cell_list, sigma_mV: float, cost: dict, delay: int, n_noise: int, rng):
    """Enumerate every logged state of the training cells (with n_noise noisy replicas) and the
    reward/next-state of both actions, using exactly the env's reward definition."""
    env = ForecastReplayEnv(cells, cell_list, sigma_mV=sigma_mV, cost=cost, seed=0, delay=delay)
    S, S2, r_cont, term, r_ret = [], [], [], [], []
    sig = sigma_mV / 1000.0
    for name in cell_list:
        c = cells[name]; n = len(c["t"]); eol = c["eol"]; end = int(c["t"][-1])
        for rep in range(max(n_noise, 1)):
            noise = rng.normal(0, sig, (n, 3)) if sig > 0 else np.zeros((n, 3))
            obs = np.stack([
                (c["f10"] + noise[:, 0] - VTH) * SCALE, (c["f25"] + noise[:, 1] - VTH) * SCALE,
                (c["f50"] + noise[:, 2] - VTH) * SCALE, c["hw25"] * SCALE, (c["v"] - VTH) * SCALE,
                c["soh"] / 100.0, c["t"] / 2500.0], axis=1).astype(np.float32)
            obs = np.clip(obs, -5, 5)
            for i in range(n):
                t = int(c["t"][i])
                # retire now
                t_ret = t + delay
                if eol is not None:
                    rr = -cost["C_fail"] if t_ret > eol else cost["c_life"] * min(delay, max(eol - t, 0))
                else:
                    rr = -cost["C_FA"] + cost["c_life"] * min(delay, max(end - t, 0))
                # continue
                if eol is not None and t >= eol:
                    rc, tm, s2 = -cost["C_fail"], True, obs[i]
                elif i + 1 >= n:
                    rc, tm, s2 = (-cost["C_fail"] if eol is not None else cost["c_life"]), True, obs[i]
                else:
                    rc, tm, s2 = cost["c_life"], False, obs[i + 1]
                S.append(obs[i]); S2.append(s2); r_cont.append(rc); term.append(tm); r_ret.append(rr)
    return (np.asarray(S), np.asarray(S2), np.asarray(r_cont, dtype=np.float32),
            np.asarray(term, dtype=bool), np.asarray(r_ret, dtype=np.float32))


class FQIPolicy:
    name = "fqi"
    def __init__(self, n_iter: int = 25, gamma: float = 1.0, margin: float = 0.0, seed: int = 0,
                 max_iter_gbr: int = 200, max_depth: int = 6):
        self.n_iter, self.gamma, self.margin, self.seed = n_iter, gamma, margin, seed
        self.kw = dict(max_iter=max_iter_gbr, max_depth=max_depth, learning_rate=0.1, random_state=seed)
        self.q_cont = None

    def fit(self, cells, train_cells, sigma_mV, cost, delay, n_noise=2):
        rng = np.random.RandomState(self.seed)
        S, S2, rc, tm, rr = build_transitions(cells, train_cells, sigma_mV, cost, delay, n_noise, rng)
        # Q_retire is known exactly as a function of the (hidden) time-to-EOL; the policy must
        # estimate it from the observation, so it is regressed too.
        self.q_ret = HistGradientBoostingRegressor(**self.kw).fit(S, rr)
        q_next = np.zeros(len(S), dtype=np.float32)
        for k in range(self.n_iter):
            y = rc + np.where(tm, 0.0, self.gamma * q_next)
            self.q_cont = HistGradientBoostingRegressor(**self.kw).fit(S, y)
            q_next = np.maximum(self.q_cont.predict(S2), self.q_ret.predict(S2)).astype(np.float32)
        return self

    def act(self, obs, env):
        o = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        return 1 if self.q_ret.predict(o)[0] >= self.q_cont.predict(o)[0] - self.margin else 0
