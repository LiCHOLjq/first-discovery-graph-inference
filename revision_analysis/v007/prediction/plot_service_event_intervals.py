"""Draw the fixed-Cora fidelity intervals from shift_precision.json (Matplotlib)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("shift_precision.json"))
    parser.add_argument("--output",type=Path,default=Path("service_event_intervals.pdf"))
    args=parser.parse_args()
    data=json.loads(args.data.read_text())["panels"]
    designs=[([8,2],"uniform"),([8,2],"neighbor_enriched"),
             ([2,8],"uniform"),([2,8],"neighbor_enriched")]
    panels=[next(r for r in data if r["fanout"]==fan and r["law"]==law) for fan,law in designs]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    fig,ax=plt.subplots(figsize=(6.65,3.48))
    fig.subplots_adjust(left=.202,right=.982,top=.845,bottom=.18)
    ax.axvspan(-1,1,color="#eef3f5",zorder=0)
    for x in [-1,1]: ax.axvline(x,color="#82949b",lw=.8,ls=(0,(4,3)),zorder=1)
    ax.axvline(0,color="#8c969a",lw=.8,zorder=1)
    specs=[("original_conditional",.22,"#25445c","o","Direct simulator"),
           ("original_native",0,"#a95416","s","Native, 1,024 draws"),
           ("fresh_native",-.22,"#00766b","^","Native, 4,096 draws")]
    for key,offset,color,marker,label in specs:
        for i,r in enumerate(panels):
            stat=r[key]; m=stat["estimate"]
            lo,hi=r["direct_simultaneous_bounds"] if key=="original_conditional" else stat["interval"]
            ax.errorbar(m,3-i+offset,xerr=[[m-lo],[hi-m]],color=color,fmt=marker,
                        ms=5.4,capsize=2.9,elinewidth=1.2,markeredgewidth=.85,
                        markerfacecolor="white" if key=="original_native" else color,
                        label=label if i==0 else None,zorder=3)
    ax.set_yticks([3,2,1,0],["[8,2]   Uniform","[8,2]   Enriched","[2,8]   Uniform","[2,8]   Enriched"])
    ax.set_ylim(-.49,3.49);ax.set_xlim(-1.72,1.12)
    ax.set_xticks([-1.5,-1,-.5,0,.5,1]);ax.tick_params(axis="y",length=0,pad=8)
    ax.tick_params(axis="x",length=3,width=.7,color="#606d72")
    ax.axhline(1.5,color="#ccd4d7",lw=.65)
    for side in ["left","right","top"]:ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#8a979b");ax.spines["bottom"].set_linewidth(.7)
    ax.set_xlabel("Merged minus singleton failure probability (percentage points)",labelpad=7)
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.50,.987),
               frameon=False,ncol=3,columnspacing=1.6,handletextpad=.4,handlelength=1.4)
    fig.savefig(args.output)
    plt.close(fig)

if __name__=="__main__":
    main()

