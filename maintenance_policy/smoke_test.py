# smoke_test.py - fits the fitted-Q policy on five held-out cells at two noise levels and prints its
# outcome next to the threshold rule (about 2-3 min on CPU). A quick check that the environment,
# the policy and the data file work together before launching run_all.ps1.
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_env import ForecastReplayEnv, load_cells, DEFAULT_COST
from policies import run_episode, ThresholdPolicy
from fqi_policy import FQIPolicy
cells = load_cells(str(Path(__file__).resolve().parent.parent / "forecasts" / "forecasts.csv"), "gru"); CELLS = sorted(cells)
for sigma in [0, 20]:
    for held in ["VAH07", "VAH10", "VAH27", "VAH23", "VAH01"]:
        t0 = time.time(); tr = [c for c in CELLS if c != held]
        pol = FQIPolicy(seed=0).fit(cells, tr, sigma, DEFAULT_COST, 10, n_noise=(3 if sigma else 1))
        r = run_episode(ForecastReplayEnv(cells, [held], sigma, DEFAULT_COST, 777, delay=10), pol, held, seed=1000 + sigma)
        rt = run_episode(ForecastReplayEnv(cells, [held], sigma, DEFAULT_COST, 777, delay=10), ThresholdPolicy(2.60), held, seed=1000 + sigma)
        print(f"sigma={sigma} {held}  FQI: {r['outcome']} lead={r['lead']} cost={r['cost']}  | threshold: {rt['outcome']} lead={rt['lead']} cost={rt['cost']}  ({time.time()-t0:.0f}s)", flush=True)
print("smoke test finished", flush=True)
