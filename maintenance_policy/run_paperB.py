"""
run_paperB.py — Paper B experiment: policy value vs forecast accuracy.

For each forecast-noise level sigma and each LOCO fold (held-out cell):
    threshold policy (2.60 V, K={10,25,50})     -> evaluated on the held-out cell
    SOH baselines (80 %, 85 %)                  -> evaluated on the held-out cell
    PPO agent trained on the other 21 cells     -> evaluated on the held-out cell (n seeds)
Outputs (in paperB/results/):
    percell_<tag>.csv   one row per (sigma, policy, seed, cell)
    summary_<tag>.csv   fleet metrics per (sigma, policy, seed)
Usage:
    python run_paperB.py --mode quick     # sigma {0,20}, 1 seed, 40k steps  (~15-25 min)
    python run_paperB.py --mode full      # sigma {0,10,20,40}, 3 seeds, 150k steps (hours; run overnight)
    python run_paperB.py --mode nolearn   # threshold + SOH only, all sigmas (seconds)
"""
from __future__ import annotations
import argparse, json, time, os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forecast_env import ForecastReplayEnv, load_cells, DEFAULT_COST
from policies import ThresholdPolicy, SOHPolicy, RLPolicy, run_episode, summarise

FORECASTS = HERE.parent / "forecasts" / "forecasts.csv"
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="quick", choices=["quick", "full", "nolearn"])
ap.add_argument("--model", default="gru", choices=["gru", "xgb"])
ap.add_argument("--cfail", type=float, default=DEFAULT_COST["C_fail"])
ap.add_argument("--cfa", type=float, default=DEFAULT_COST["C_FA"])
ap.add_argument("--delay", type=int, default=10, help="missions between retire decision and removal (10 = thesis maintenance window; 0 = instantaneous)")
ap.add_argument("--steps", type=int, default=0, help="override PPO timesteps")
ap.add_argument("--sigmas", type=str, default="", help="override noise levels, e.g. 0,10,20,40")
ap.add_argument("--seeds", type=str, default="", help="override seeds, e.g. 0,1,2")
ap.add_argument("--agent", default="fqi", choices=["fqi", "ppo", "both"], help="learned policy: offline fitted Q-iteration (default) and/or online PPO")
args = ap.parse_args()

if args.mode == "quick":
    SIGMAS, SEEDS, STEPS = [0, 20], [0], 60_000
elif args.mode == "full":
    SIGMAS, SEEDS, STEPS = [0, 10, 20, 40], [0, 1, 2], 150_000
else:
    SIGMAS, SEEDS, STEPS = [0, 10, 20, 40], [0], 0
if args.steps and STEPS:
    STEPS = args.steps
if args.sigmas:
    SIGMAS = [int(x) for x in args.sigmas.split(",")]
if args.seeds:
    SEEDS = [int(x) for x in args.seeds.split(",")]
COST = dict(DEFAULT_COST, C_fail=args.cfail, C_FA=args.cfa)
DELAY = args.delay
tag = f"{args.mode}_{args.model}_cf{int(args.cfail)}_cfa{int(args.cfa)}_d{DELAY}_{args.agent}"

cells = load_cells(str(FORECASTS), model=args.model)
CELLS = sorted(cells)
print(f"loaded {len(CELLS)} cells; EOL cells = {sum(cells[c]['eol'] is not None for c in CELLS)}; tag={tag}")
json.dump(dict(mode=args.mode, model=args.model, cost=COST, delay=DELAY, sigmas=SIGMAS, seeds=SEEDS, steps=STEPS,
               forecasts_csv=str(FORECASTS.relative_to(HERE.parent)).replace("\\", "/"), started=time.strftime("%Y-%m-%d %H:%M")),
          open(OUT / f"config_{tag}.json", "w"), indent=2)

rows = []
t0 = time.time()
for sigma in SIGMAS:
    # ---- non-learning policies: one pass over all cells (held-out == every cell, no training) ----
    for pol in [ThresholdPolicy(2.60), ThresholdPolicy(2.55), SOHPolicy(80), SOHPolicy(85)]:
        env = ForecastReplayEnv(cells, CELLS, sigma_mV=sigma, cost=COST, seed=123, delay=DELAY)
        for c in CELLS:
            r = run_episode(env, pol, c, seed=1000 + sigma); r.update(sigma=sigma, seed=0); rows.append(r)
    print(f"sigma={sigma}: threshold/SOH done ({time.time()-t0:.0f}s)")
    if STEPS == 0:
        continue
    # ---- offline fitted Q-iteration, leave-one-cell-out ----
    if args.agent in ("fqi", "both"):
        from fqi_policy import FQIPolicy
        for seed in SEEDS:
            for held in CELLS:
                train_cells = [c for c in CELLS if c != held]
                pol = FQIPolicy(seed=seed).fit(cells, train_cells, sigma, COST, DELAY, n_noise=(3 if sigma > 0 else 1))
                env_te = ForecastReplayEnv(cells, [held], sigma_mV=sigma, cost=COST, seed=777, delay=DELAY)
                r = run_episode(env_te, pol, held, seed=1000 + sigma); r.update(sigma=sigma, seed=seed); rows.append(r)
                print(f"  FQI sigma={sigma} seed={seed} held={held}: {r['outcome']} lead={r['lead']} cost={r['cost']:.0f} ({time.time()-t0:.0f}s)")
                pd.DataFrame(rows).to_csv(OUT / f"percell_{tag}.csv", index=False)
    if args.agent == "fqi":
        continue
    # ---- PPO, leave-one-cell-out (kept as the documented negative result) ----
    from stable_baselines3 import PPO
    for seed in SEEDS:
        for held in CELLS:
            train_cells = [c for c in CELLS if c != held]
            env_tr = ForecastReplayEnv(cells, train_cells, sigma_mV=sigma, cost=COST, seed=seed, delay=DELAY)
            model = PPO("MlpPolicy", env_tr, learning_rate=3e-4, n_steps=4096, batch_size=128, n_epochs=10,
                        gamma=0.999, gae_lambda=0.97, clip_range=0.2, ent_coef=0.01, seed=seed, verbose=0, device="cpu")
            model.learn(total_timesteps=STEPS)
            env_te = ForecastReplayEnv(cells, [held], sigma_mV=sigma, cost=COST, seed=777, delay=DELAY)
            r = run_episode(env_te, RLPolicy(model, "ppo"), held, seed=1000 + sigma); r.update(sigma=sigma, seed=seed); rows.append(r)
            print(f"  sigma={sigma} seed={seed} held={held}: {r['outcome']} lead={r['lead']} cost={r['cost']:.0f} ({time.time()-t0:.0f}s)")
            pd.DataFrame(rows).to_csv(OUT / f"percell_{tag}.csv", index=False)  # checkpoint

df = pd.DataFrame(rows)
df.to_csv(OUT / f"percell_{tag}.csv", index=False)
summ = []
for (sigma, pol, seed), g in df.groupby(["sigma", "policy", "seed"]):
    s = summarise(g); s.update(sigma=sigma, policy=pol, seed=seed); summ.append(s)
S = pd.DataFrame(summ).sort_values(["sigma", "policy", "seed"])
S.to_csv(OUT / f"summary_{tag}.csv", index=False)
print(S.to_string(index=False))
