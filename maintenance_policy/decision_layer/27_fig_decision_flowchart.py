# 27_fig_decision_flowchart.py - EXAMINER NOTE D3.  (v2 after visual self-review)
# Figure 5.2: proposed maintenance decision support methodology, drawn along the examiner's flow:
#   Battery data -> Prediction -> Health/Fault Assessment -> Alarm -> Maintenance Decision -> Action
# with the three branches (no alarm / alarm with sufficient lead / very low margin).
# v2 fixes: (a) branch row centred and inset from the canvas edges; (b) monitoring loop routed clearly
# down the left margin with its label ON the curve; (c) arrowheads on the branch drops;
# (d) CORRECTNESS FIX - lead time is estimated ONLINE as the smallest forecast horizon whose predicted
#     landing voltage breaches V_th, NOT as (EOL - i), since the true EOL is unknown in deployment.
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from config import DATA_DIR, WORK_DIR

BASE = WORK_DIR
FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

NAVY, GOLD, RED, GREEN, GREY = "#0F2A44", "#D49116", "#B22222", "#1F6F43", "#6B7280"
FS_T, FS_B, FS_S = 10.2, 8.9, 7.9

fig, ax = plt.subplots(figsize=(7.4, 8.6))
ax.set_xlim(0, 100); ax.set_ylim(14, 122); ax.axis("off")

def box(x, y, w, h, title, body, ec=NAVY, fc="white", lw=1.25, tfs=FS_T, bfs=FS_B):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
                                ec=ec, fc=fc, lw=lw, zorder=2))
    cx = x + w / 2
    ax.text(cx, y + h * 0.70, title, ha="center", va="center", fontsize=tfs,
            fontweight="bold", color=ec, zorder=3)
    ax.text(cx, y + h * 0.29, body, ha="center", va="center", fontsize=bfs,
            color="#1a1a1a", zorder=3, linespacing=1.35)

def vdown(x, y1, y2, color=NAVY, lw=1.2):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>", mutation_scale=13,
                                 lw=lw, color=color, zorder=1))

CX, W = 25, 50

box(CX, 110, W, 9.0, "1.  Battery data",
    "Per-mission telemetry: landing $V_{min}$, current,\ntemperature, charge protocol, mission index")
vdown(50, 110, 104.2)
box(CX, 95, W, 9.0, "2.  Prediction",
    "Residual GRU forecasts landing $V_{min}$\nat $k \\in \\{10,\\,25,\\,50\\}$ missions ahead")
vdown(50, 95, 89.2)
box(CX, 79.4, W, 9.6, "3.  Health / fault assessment",
    "Predicted margin  $M_i = \\min_k \\hat{y}_{i+k} - V_{th}$\n"
    "against  $V_{th} = 2.55$ V  (study-specific)", ec=GOLD)
vdown(50, 79.4, 73.6, GOLD)
box(CX, 63.8, W, 9.6, "4.  Alarm generation",
    "Fire if  $\\min_k \\hat{y}_{i+k} \\leq V_{alarm} = 2.60$ V\n"
    "(94 % detection at 0 false alarms on this fleet)", ec=GOLD)
vdown(50, 63.8, 58.0, GOLD)
box(CX, 48.2, W, 9.6, "5.  Maintenance decision",
    "Estimated lead  $\\hat{L}_i = \\min\\,\\{\\,k : \\hat{y}_{i+k} \\leq V_{th}\\,\\}$\n"
    "compared with the actionable minimum  $L_{min} = 10$", ec=RED, lw=1.5)

# --- branch bus, centred and inset ---
BW, BH, BY = 25.0, 15.8, 23.5
XS = [8.5, 37.5, 66.5]
CS = [x + BW / 2 for x in XS]          # 21.0, 50.0, 79.0  -> symmetric about 50
ax.plot([50, 50], [48.2, 42.4], color=RED, lw=1.2, zorder=1)
ax.plot([CS[0], CS[2]], [42.4, 42.4], color=RED, lw=1.2, zorder=1)
for cx in CS:
    ax.add_patch(FancyArrowPatch((cx, 42.4), (cx, BY + BH + 0.9), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color=RED, zorder=1))
ax.text(50, 44.6, "6.  Recommended action", ha="center", va="center", fontsize=FS_T,
        fontweight="bold", color=RED, zorder=4,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))

box(XS[0], BY, BW, BH, "Continue operation",
    "$\\bf{No\\ alarm}$   $M_i > 0$\n\nKeep the cell in service\nand re-evaluate after\nthe next mission",
    ec=GREEN, fc="#F3F9F5", tfs=9.4, bfs=8.0)
box(XS[1], BY, BW, BH, "Schedule maintenance",
    "$\\bf{Alarm,\\ lead\\ sufficient}$\n$\\hat{L}_i \\geq 10$ missions\n\nBook inspection or "
    "replacement\nin the next planned ground slot",
    ec=GOLD, fc="#FEF9EF", tfs=9.4, bfs=8.0)
box(XS[2], BY, BW, BH, "Immediate action",
    "$\\bf{Margin\\ exhausted}$\n$M_i \\leq 0$  or  $\\hat{L}_i < 10$\n\nPrioritise removal: ground\n"
    "the cell and replace it\nbefore the next flight",
    ec=RED, fc="#FDF3F3", tfs=9.4, bfs=8.0)

# --- monitoring loop: explicit orthogonal route up the free left gutter (x = 3), so it cannot
#     clip the chain boxes (whose left edge sits at x = 24.4) ---
GUT, YMID = 3.0, BY + BH / 2
ax.plot([XS[0], GUT], [YMID, YMID], color=GREY, lw=1.1, ls=(0, (5, 3)), zorder=1)
ax.plot([GUT, GUT], [YMID, 114.5], color=GREY, lw=1.1, ls=(0, (5, 3)), zorder=1)
ax.add_patch(FancyArrowPatch((GUT, 114.5), (CX - 0.9, 114.5), arrowstyle="-|>",
                             mutation_scale=12, lw=1.1, color=GREY, ls=(0, (5, 3)), zorder=1))
ax.text(GUT, 74, "monitoring loop  (next mission)", ha="center", va="center", fontsize=FS_S,
        color=GREY, style="italic", rotation=90, zorder=4,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))

ax.text(50, 17.4,
        "Thresholds, horizons and the actionable lead-time minimum are study-specific parameters of "
        "this dataset and duty cycle;\nthe structure of the methodology is transferable, "
        "the numerical values require recalibration.",
        ha="center", va="center", fontsize=FS_S, color=GREY, style="italic", linespacing=1.4)

plt.tight_layout(pad=0.3)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"ch5_decision_methodology.{ext}", dpi=300, bbox_inches="tight",
                facecolor="white")
plt.close(fig)
print("WROTE figures/ch5_decision_methodology.png / .pdf")
