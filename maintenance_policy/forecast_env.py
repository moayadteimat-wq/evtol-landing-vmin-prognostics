"""
forecast_env.py — Forecast-driven replay environment for Paper B.

Each episode replays ONE real cell from the frozen forecasts.csv (Paper A, LOCO
forecasts). The agent sees the landing-Vmin forecasts at k = 10/25/50 missions
ahead (plus conformal half-width, the last observed Vmin, capacity-SOH and age)
and decides, mission by mission, whether to keep flying or retire the cell.

State (7 floats, all dimensionless):
    s = [ (f10 - Vth)*S, (f25 - Vth)*S, (f50 - Vth)*S, hw90_25*S,
          (v_t - Vth)*S, soh/100, t/2500 ]        with S = 5 (so 0.2 V -> 1.0)
Actions:
    0 = continue, 1 = retire now
Episode ends when: retired, functional failure reached (missed), or end of record.
Cost (reward = -cost), per episode:
    missed failure (reach EOL without retiring)      : C_fail
    retire an EOL cell at mission t                  : c_life * (EOL - t)        (life discarded)
    retire a cell that never fails ("false alarm")   : C_FA + c_life * (end - t)
Forecast noise: zero-mean Gaussian with sd sigma_mV is added to the three forecasts
(independently per step) — the Paper B experiment variable "policy value vs forecast accuracy".
"""
from __future__ import annotations
import numpy as np, pandas as pd
import gymnasium as gym
from gymnasium import spaces

VTH = 2.55
K_SET = (10, 25, 50)
SCALE = 5.0

DEFAULT_COST = dict(C_fail=100.0, c_life=1.0, C_FA=10.0)


def load_cells(forecasts_csv: str, model: str = "gru") -> dict:
    """Return {cell: dict(arrays)} with one row per anchor mission, forecasts forward-filled."""
    df = pd.read_csv(forecasts_csv)
    col = f"y_pred_{model}"
    cells = {}
    for c, g in df.groupby("cell"):
        w = g.pivot_table(index="mission_idx", columns="k", values=col)
        hw = g.pivot_table(index="mission_idx", columns="k", values="halfwidth90_V")
        st = g.drop_duplicates("mission_idx").set_index("mission_idx")[["land_vmin", "soh_pct", "eol_mission", "group"]]
        idx = st.index.sort_values()
        f = {k: w.reindex(idx)[k].ffill().bfill().to_numpy() if k in w else np.full(len(idx), np.nan) for k in K_SET}
        for k in K_SET:
            f[k] = np.where(np.isnan(f[k]), st.land_vmin.reindex(idx).to_numpy(), f[k])
        eol = st.eol_mission.iloc[0]
        cells[c] = dict(
            t=idx.to_numpy(),
            f10=f[10], f25=f[25], f50=f[50],
            hw25=hw.reindex(idx)[25].ffill().bfill().to_numpy() if 25 in hw else np.full(len(idx), 0.05),
            v=st.land_vmin.reindex(idx).to_numpy(),
            soh=st.soh_pct.reindex(idx).ffill().bfill().fillna(100).to_numpy(),
            eol=(int(eol) if pd.notna(eol) else None),
            group=str(st.group.iloc[0]),
        )
    return cells


class ForecastReplayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cells: dict, cell_list: list, sigma_mV: float = 0.0, cost: dict | None = None, seed: int = 0, delay: int = 0):
        """delay: missions between the retire decision and the cell actually leaving service
        (0 = immediate retirement; 10 = the maintenance window assumed in the thesis)."""
        super().__init__()
        self.cells, self.cell_list = cells, list(cell_list)
        self.sigma = sigma_mV / 1000.0
        self.cost = dict(DEFAULT_COST, **(cost or {}))
        self.delay = int(delay)
        self.rng = np.random.RandomState(seed)
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(7,), dtype=np.float32)
        self.cur = None; self.i = 0; self.forced_cell = None

    def set_cell(self, cell: str | None):
        """Force the next episodes to replay one cell (used for evaluation)."""
        self.forced_cell = cell

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        name = self.forced_cell or self.cell_list[self.rng.randint(len(self.cell_list))]
        self.cur = self.cells[name]; self.name = name; self.i = 0
        return self._obs(), {"cell": name}

    def _obs(self):
        c, i = self.cur, self.i
        n = self.rng.normal(0, self.sigma, 3) if self.sigma > 0 else np.zeros(3)
        o = np.array([
            (c["f10"][i] + n[0] - VTH) * SCALE,
            (c["f25"][i] + n[1] - VTH) * SCALE,
            (c["f50"][i] + n[2] - VTH) * SCALE,
            c["hw25"][i] * SCALE,
            (c["v"][i] - VTH) * SCALE,
            c["soh"][i] / 100.0,
            c["t"][i] / 2500.0,
        ], dtype=np.float32)
        self.last_noisy = (c["f10"][i] + n[0], c["f25"][i] + n[1], c["f50"][i] + n[2])
        return np.clip(o, -5, 5)

    def step(self, action: int):
        """Reward is DENSE and equivalent to minus the episode cost up to a constant:
        +c_life for every mission flown, -C_fail on a missed failure, -C_FA on a false alarm, 0 on retirement.
        (Return = missions flown - penalties = -(life discarded + penalties) + total life.)
        The 'cost' field in info is the accounting cost used for the paper's metrics."""
        c = self.cur; t = int(c["t"][self.i]); eol = c["eol"]; end = int(c["t"][-1])
        info = {"cell": self.name, "t": t, "eol": eol, "outcome": None, "lead": None, "cost": 0.0}
        if action == 1:  # retire (effective after the maintenance delay)
            t_ret = t + self.delay
            if eol is not None:
                if t_ret > eol:  # failure happens inside the maintenance window (lead >= delay is enough)
                    cost = self.cost["C_fail"]
                    info.update(outcome="missed", lead=eol - t, cost=cost, t=t)
                    return self._obs(), -cost, True, False, info
                lead = eol - t_ret
                cost = self.cost["c_life"] * max(lead, 0)
                info.update(outcome="detected" if (eol - t) >= 10 else "late", lead=eol - t, cost=cost)
                return self._obs(), float(self.cost["c_life"] * min(self.delay, max(eol - t, 0))), True, False, info
            else:
                cost = self.cost["C_FA"] + self.cost["c_life"] * max(end - t_ret, 0)
                info.update(outcome="false_alarm", lead=None, cost=cost)
                return self._obs(), -self.cost["C_FA"] + float(self.cost["c_life"] * min(self.delay, max(end - t, 0))), True, False, info
        # continue
        if eol is not None and t >= eol:  # failure reached while still flying
            cost = self.cost["C_fail"]
            info.update(outcome="missed", lead=0, cost=cost)
            return self._obs(), -cost, True, False, info
        self.i += 1
        if self.i >= len(c["t"]):  # end of the forecast record
            self.i -= 1
            if eol is not None:  # EOL is the last mission of the record (e.g. VAH11): the failure is reached
                cost = self.cost["C_fail"]
                info.update(outcome="missed", lead=0, cost=cost)
                return self._obs(), -cost, True, False, info
            info.update(outcome="survived", cost=0.0)
            return self._obs(), float(self.cost["c_life"]), True, False, info
        return self._obs(), float(self.cost["c_life"]), False, False, info
