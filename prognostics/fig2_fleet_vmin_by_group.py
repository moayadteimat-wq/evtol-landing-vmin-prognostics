# fig2_fleet_vmin_by_group.py - Paper A Fig. 2: landing voltage minimum of every clean mission for the 22-cell
# fleet, coloured by protocol group, VAH07 highlighted. Reads results/modeling_dataset.parquet and
# results/lopo_cell_groups.csv; writes figures/paperA_fig2_fleet_vmin_by_group.png/.pdf and results/protocol_groups.csv.
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8})

D = pd.read_parquet(RES / "modeling_dataset.parquet")
D = D[D["clean"] == 1] if "clean" in D else D

def group_of(r):
    if r.eoc_V < 4.19: return "EOC voltage"
    if r.p_scale < 0.99: return "Discharge power"
    if r.amb_C != 25: return "Ambient temperature"
    if r.chg_C != 1.0: return "Charge current"
    if r.cruise_s_nom != 800: return "Cruise duration"
    return "Baseline"

cells = D.groupby("cell").first().reset_index()
cells["group"] = cells.apply(group_of, axis=1)
# authoritative grouping is the LOPO group file; the rule above is the fallback
GN = {"baseline": "Baseline", "cruise_time": "Cruise duration", "power_reduction": "Discharge power",
      "charge_current": "Charge current", "eoc_voltage": "EOC voltage", "temperature": "Ambient temperature"}
try:
    LG = pd.read_csv(RES / "lopo_cell_groups.csv")
    gmap = {c: GN[g] for c, g in zip(LG.cell, LG.group)}
    cells["group"] = cells.cell.map(gmap)
except Exception as e:
    print(f"lopo_cell_groups.csv not used: {e!r}")
    gmap = dict(zip(cells.cell, cells.group))

palette = {"Baseline": "#4d4d4d", "Cruise duration": "#1a73e8", "Discharge power": "#188038",
           "Charge current": "#e8710a", "EOC voltage": "#c5221f", "Ambient temperature": "#8e24aa"}
fig, ax = plt.subplots(figsize=(8.6, 4.8))
seen = set()
for c, g in D.groupby("cell"):
    grp = gmap[c]
    is07 = c == "VAH07"
    ax.plot(g.mission_idx, g.land_vmin, lw=2.2 if is07 else 0.9, alpha=1.0 if is07 else 0.75,
            color=palette[grp], label=grp if grp not in seen else None, zorder=5 if is07 else 2)
    seen.add(grp)
ax.axhline(2.55, ls="--", color="crimson", lw=1.2)
ax.text(D.mission_idx.max() * 0.985, 2.556, "functional threshold 2.55 V", ha="right", va="bottom", fontsize=8, color="crimson")
ax.annotate("VAH07 (4.0 V EOC): 99.9 % capacity-SOH,\nfirst functional failure, mission 226",
            xy=(226, 2.55), xytext=(1150, 2.585), fontsize=8, color=palette["EOC voltage"],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=palette["EOC voltage"], alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=palette["EOC voltage"], lw=1, connectionstyle="arc3,rad=0.15"))
ax.set_xlabel("Mission index"); ax.set_ylabel("Landing voltage minimum  (V)")
ax.set_ylim(2.45, max(3.05, D.land_vmin.max() + 0.02))
ax.grid(alpha=0.25); ax.legend(title="Protocol group (one factor varied)", fontsize=8, title_fontsize=8, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "paperA_fig2_fleet_vmin_by_group.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "paperA_fig2_fleet_vmin_by_group.pdf", bbox_inches="tight")
plt.close(fig)
cells[["cell", "group", "amb_C", "chg_C", "eoc_V", "cruise_s_nom", "p_scale"]].to_csv(RES / "protocol_groups.csv", index=False)
print("saved", FIG / "paperA_fig2_fleet_vmin_by_group.png")
