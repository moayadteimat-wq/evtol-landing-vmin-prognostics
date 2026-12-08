"""
policies.py — the three decision policies compared in Paper B, all acting on the
same ForecastReplayEnv observation, plus a common evaluator.

ThresholdPolicy : thesis Eq. (5.1) — retire at the first mission where any forecast
                  in K = {10, 25, 50} is <= V_alarm (default 2.60 V).
SOHPolicy       : capacity-based baseline — retire when capacity-SOH <= soh_pct.
RLPolicy        : wraps a trained stable-baselines3 model (deterministic actions).
"""
from __future__ import annotations
import numpy as np, pandas as pd
from forecast_env import VTH, SCALE


class ThresholdPolicy:
    name = "threshold"
    def __init__(self, v_alarm: float = 2.60):
        self.v_alarm = v_alarm
        self.name = f"threshold_{v_alarm:.3f}"
    def act(self, obs, env):
        f10, f25, f50 = env.last_noisy  # noisy forecasts in volts (same noise the RL agent sees)
        return 1 if min(f10, f25, f50) <= self.v_alarm else 0


class SOHPolicy:
    def __init__(self, soh_pct: float = 80.0):
        self.soh_pct = soh_pct
        self.name = f"soh_{soh_pct:.0f}"
    def act(self, obs, env):
        return 1 if obs[5] * 100.0 <= self.soh_pct else 0


class RLPolicy:
    def __init__(self, model, name="ppo"):
        self.model, self.name = model, name
    def act(self, obs, env):
        a, _ = self.model.predict(obs, deterministic=True)
        return int(a)


def run_episode(env, policy, cell: str, seed: int = 0):
    env.set_cell(cell)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    while True:
        a = policy.act(obs, env)
        obs, r, done, trunc, info = env.step(a)
        total += r
        if done or trunc:
            break
    env.set_cell(None)
    return dict(cell=cell, policy=policy.name, outcome=info["outcome"], lead=info["lead"],
                retire_t=(info["t"] if info["outcome"] in ("detected", "late", "false_alarm") else None),
                eol=info["eol"], cost=float(info["cost"]), rl_return=total)


def summarise(rows: pd.DataFrame) -> dict:
    """Fleet metrics from per-cell rows (one row per cell)."""
    eolc = rows[rows.eol.notna()]
    non = rows[rows.eol.isna()]
    det = (eolc.outcome == "detected").sum()
    late = (eolc.outcome == "late").sum()
    miss = (eolc.outcome == "missed").sum()
    fa = (non.outcome == "false_alarm").sum()
    # thesis convention (Tables 5.1/5.4, G.1): 'missed' = not usefully detected (late counts as missed);
    # median lead and life discarded are taken over USEFUL detections only (lead >= 10)
    useful = eolc[eolc.outcome == "detected"]
    leads = useful["lead"]
    disc = useful.apply(lambda r: r.lead / r.eol, axis=1) if len(useful) else pd.Series(dtype=float)
    return dict(n_eol=len(eolc), n_non=len(non), detected=int(det), late=int(late), missed=int(miss),
                missed_thesis=int(miss + late), detection_rate=det / max(len(eolc), 1), false_alarms=int(fa),
                median_lead=float(leads.median()) if len(leads) else np.nan,
                life_discarded_pct=float(100 * disc.median()) if len(disc) else np.nan,
                total_cost=float(rows.cost.sum()), mean_cost_per_cell=float(rows.cost.mean()))
