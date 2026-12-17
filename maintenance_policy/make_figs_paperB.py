"""make_figs_paperB.py — Figs. 3 and 4 of Paper B from paperB/results (12 Oct 2026).
Run:  python make_figs_paperB.py   (from the paperB folder; writes results/paperB_fig3_*.png|pdf and paperB_fig4_*.png|pdf at 300 dpi)
Per-cell data for Fig. 4 are transcribed from percell_full_gru_cf100_cfa10_d10_fqi.csv (sigma 0 and 40)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"mathtext.fontset":"dejavuserif"})
R=Path(__file__).resolve().parent/"results"

# ---------- Fig 3 : cost, detection, false alarms vs sigma, three cost ratios ----------
files={"100 : 1 : 10":R/"summary_full_gru_cf100_cfa10_d10_fqi.csv","500 : 1 : 10":R/"summary_quick_gru_cf500_cfa10_d10_fqi.csv","1000 : 1 : 10":R/"summary_quick_gru_cf1000_cfa10_d10_fqi.csv"}
fig,axes=plt.subplots(3,3,figsize=(7.2,6.0),sharex=True)
sig=[0,10,20,40]
for j,(lab,f) in enumerate(files.items()):
    d=pd.read_csv(f)
    g=d.groupby(["sigma","policy"]).agg(det=("detected","mean"),det_sd=("detected","std"),fa=("false_alarms","mean"),fa_sd=("false_alarms","std"),cost=("total_cost","mean"),cost_sd=("total_cost","std")).reset_index()
    for pol,mk,col,name in [("threshold_2.600","s","k","Threshold 2.60 V"),("fqi","o","tab:red","Fitted-Q (mean ± sd, 3 seeds)"),("soh_85","D","tab:gray","Capacity-SOH 85 %")]:
        q=g[g.policy==pol].sort_values("sigma")
        axes[0,j].errorbar(q.sigma,q.cost,yerr=q.cost_sd.fillna(0),marker=mk,ms=4,color=col,lw=1.2,capsize=2,label=name)
        axes[1,j].errorbar(q.sigma,q.det,yerr=q.det_sd.fillna(0),marker=mk,ms=4,color=col,lw=1.2,capsize=2)
        axes[2,j].errorbar(q.sigma,q.fa,yerr=q.fa_sd.fillna(0),marker=mk,ms=4,color=col,lw=1.2,capsize=2)
    axes[0,j].set_title(r"$C_\mathrm{fail} : c_\mathrm{life} : C_\mathrm{FA}$ = "+lab,fontsize=8.5,pad=14)
    axes[0,j].set_yscale("log"); axes[0,j].set_ylim(700,15000)
    axes[1,j].set_ylim(5,17.5); axes[1,j].set_yticks([6,8,10,12,14,16]); axes[1,j].axhline(16,color="0.8",lw=0.8,ls=":")
    axes[2,j].set_ylim(-0.3,5.8); axes[2,j].set_yticks([0,1,2,3,4,5])
    axes[2,j].set_xlabel("Forecast noise σ (mV)"); axes[2,j].set_xticks(sig)
axes[0,0].set_ylabel(r"Fleet cost ($c_\mathrm{life}$ units)"); axes[1,0].set_ylabel("Useful detections (of 16)"); axes[2,0].set_ylabel("False-alarm cells (of 6)")
h,l=axes[0,0].get_legend_handles_labels(); axes[1,0].legend(h,l,frameon=False,fontsize=7,loc="lower right")
for a,l in zip(axes.flat,"abcdefghi"): a.text(0.02,0.97,f"({l})",transform=a.transAxes,fontweight="bold",va="top",fontsize=8.5)
fig.tight_layout(); fig.savefig(R/"paperB_fig3_cost_vs_sigma.png",dpi=300,bbox_inches="tight"); fig.savefig(R/"paperB_fig3_cost_vs_sigma.pdf",bbox_inches="tight")

# ---------- Fig 4 : per-cell lead time ----------
eol={"VAH07":226,"VAH22":524,"VAH25":534,"VAH27":549,"VAH02":584,"VAH20":592,"VAH23":681,"VAH24":738,"VAH09":790,"VAH01":810,"VAH17":946,"VAH06":948,"VAH13":1017,"VAH26":1094,"VAH05":1505,"VAH11":2202}
cells=list(eol)  # sorted by EOL
M=None
thr0={"VAH01":677,"VAH02":474,"VAH05":1494,"VAH06":833,"VAH07":144,"VAH09":722,"VAH11":2151,"VAH13":1007,"VAH17":871,"VAH20":566,"VAH22":481,"VAH23":393,"VAH24":721,"VAH25":515,"VAH26":1039,"VAH27":M}
fqi0=[{"VAH01":694,"VAH02":M,"VAH05":1487,"VAH06":858,"VAH07":145,"VAH09":747,"VAH11":2131,"VAH13":1002,"VAH17":898,"VAH20":561,"VAH22":511,"VAH23":446,"VAH24":M,"VAH25":520,"VAH26":M,"VAH27":M},
      {"VAH01":713,"VAH02":491,"VAH05":1488,"VAH06":865,"VAH07":M,"VAH09":726,"VAH11":2150,"VAH13":1004,"VAH17":896,"VAH20":561,"VAH22":510,"VAH23":496,"VAH24":M,"VAH25":M,"VAH26":M,"VAH27":M},
      {"VAH01":713,"VAH02":493,"VAH05":1488,"VAH06":872,"VAH07":M,"VAH09":730,"VAH11":2153,"VAH13":992,"VAH17":934,"VAH20":561,"VAH22":M,"VAH23":630,"VAH24":M,"VAH25":M,"VAH26":M,"VAH27":M}]
soh85={"VAH01":638,"VAH02":499,"VAH05":729,"VAH06":601,"VAH07":M,"VAH09":486,"VAH11":780,"VAH13":705,"VAH17":560,"VAH20":456,"VAH22":459,"VAH23":M,"VAH24":570,"VAH25":484,"VAH26":660,"VAH27":498}
thr40={"VAH01":558,"VAH02":385,"VAH05":1445,"VAH06":711,"VAH07":46,"VAH09":591,"VAH11":2131,"VAH13":967,"VAH17":711,"VAH20":541,"VAH22":385,"VAH23":337,"VAH24":688,"VAH25":476,"VAH26":990,"VAH27":533}
fqi40=[{"VAH01":694,"VAH02":546,"VAH05":1451,"VAH06":837,"VAH07":145,"VAH09":744,"VAH11":2131,"VAH13":967,"VAH17":841,"VAH20":545,"VAH22":M,"VAH23":544,"VAH24":M,"VAH25":514,"VAH26":1048,"VAH27":M},
       {"VAH01":719,"VAH02":546,"VAH05":1495,"VAH06":834,"VAH07":145,"VAH09":777,"VAH11":2150,"VAH13":970,"VAH17":843,"VAH20":573,"VAH22":M,"VAH23":539,"VAH24":725,"VAH25":518,"VAH26":1040,"VAH27":M},
       {"VAH01":692,"VAH02":486,"VAH05":M,"VAH06":838,"VAH07":145,"VAH09":739,"VAH11":2151,"VAH13":969,"VAH17":917,"VAH20":563,"VAH22":M,"VAH23":536,"VAH24":607,"VAH25":514,"VAH26":1048,"VAH27":M}]
def lead(d,c): return None if d[c] is None else eol[c]-d[c]
fig,axes=plt.subplots(1,2,figsize=(7.2,4.2),sharey=True)
y=np.arange(len(cells))
for ax,thr,fq,soh,title in [(axes[0],thr0,fqi0,soh85,"(a) σ = 0 mV (forecasts as issued)"),(axes[1],thr40,fqi40,None,"(b) σ = 40 mV")]:
    ax.axvspan(0.3,10,color="0.92",zorder=0); ax.axvline(10,color="0.5",lw=0.8,ls="--")
    for i,c in enumerate(cells):
        ax.text(1400,i,f"EOL {eol[c]}",fontsize=6.5,color="0.4",va="center")
        for k,d in enumerate(fq):
            L=lead(d,c)
            ax.plot([max(L,0.3) if L is not None else 0.3],[i+0.18-0.18*k],marker="o",ms=3.2,mfc="none",mec="tab:red",mew=0.9,ls="")
            if L is None: ax.plot([0.3],[i+0.18-0.18*k],marker="x",ms=3.5,color="tab:red",ls="")
        L=lead(thr,c)
        if L is None: ax.plot([0.3],[i],marker="x",ms=6,color="k",ls="")
        else: ax.plot([L],[i],marker="s",ms=4.5,color="k",ls="")
        if soh is not None:
            L=lead(soh,c)
            if L is None: ax.plot([0.3],[i-0.3],marker="x",ms=4,color="tab:gray",ls="")
            else: ax.plot([L],[i-0.3],marker="D",ms=3.5,color="tab:gray",ls="")
    ax.set_xscale("log"); ax.set_xlim(0.25,2600); ax.set_xticks([0.3,10,100,1000]); ax.set_xticklabels(["missed","10","100","1000"]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(y); ax.set_yticklabels(cells,fontsize=7.5); ax.set_title(title,fontsize=9,loc="left")
    ax.grid(axis="x",color="0.9",lw=0.6)
from matplotlib.lines import Line2D
h=[Line2D([],[],marker="s",color="k",ls="",ms=4.5,label="Threshold 2.60 V"),Line2D([],[],marker="o",mfc="none",mec="tab:red",ls="",ms=3.5,label="Fitted-Q, seeds 0–2"),Line2D([],[],marker="D",color="tab:gray",ls="",ms=3.5,label="Capacity-SOH 85 % (σ-independent, panel a)"),Line2D([],[],marker="x",color="k",ls="",ms=5,label="missed (no useful warning)")]
fig.supxlabel("Advance warning: missions between retirement and functional failure (log scale)",fontsize=9,y=0.04)
axes[0].legend(handles=h,frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(1.05,-0.2),ncol=2)
fig.tight_layout(); fig.savefig(R/"paperB_fig4_percell_lead.png",dpi=300,bbox_inches="tight"); fig.savefig(R/"paperB_fig4_percell_lead.pdf",bbox_inches="tight")
print("ok")
