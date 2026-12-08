# run_all.ps1 - the exact experiment chain behind Paper B Tables 5-6 and Figs. 3-4.
# Run from this folder: powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# Total wall time on a 4-core CPU: roughly 6-8 h (the 3-seed sweeps dominate). Outputs go to results\.
$py = "python"
Set-Location $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"
$env:LOKY_MAX_CPU_COUNT = "4"

# 1) rule-based policies only (threshold rule, capacity-SOH rules): reproduces the thesis decision layer at sigma = 0
& $py run_paperB.py --mode nolearn --delay 10
& $py run_paperB.py --mode nolearn --delay 10 --cfail 500
& $py run_paperB.py --mode nolearn --delay 10 --cfail 1000

# 2) main result: offline fitted Q-iteration, 10-mission maintenance window, 4 noise levels x 3 seeds x 22 LOCO folds
& $py run_paperB.py --mode full --delay 10 --agent fqi

# 3) cost-ratio sensitivity, 3 seeds (Table 6)
& $py run_paperB.py --mode quick --delay 10 --agent fqi --cfail 500  --sigmas 0,10,20,40 --seeds 0,1,2
& $py run_paperB.py --mode quick --delay 10 --agent fqi --cfail 1000 --sigmas 0,10,20,40 --seeds 0,1,2
& $py run_paperB.py --mode quick --delay 10 --agent fqi --cfail 100 --cfa 50 --sigmas 0,10,20,40

# 4) instantaneous-retirement variant (delay 0) and the online PPO baseline (negative result)
& $py run_paperB.py --mode quick --delay 0  --agent fqi
& $py run_paperB.py --mode quick --delay 10 --agent ppo

# 5) figures
& $py make_figs_paperB.py
