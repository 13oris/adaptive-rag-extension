"""Plot audited Development and locked historical Phase 5.5 results."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from _common import ROOT
from adaptive_rag_extension.io import read_json
from plot_phase6 import BLUE, GRAY, GREEN, ORANGE, STRATEGY_COLORS, DATASETS, figure

RESULTS = ROOT / "results/phase5_5"
FIG = RESULTS / "figures"
P = "Development only · Official FLAN-T5-XL answers"
H = "Historical exploration · 3,000 previously observed questions · 6-dataset mean"
OLD = "#827294"
METHODS = ["raw_argmax", "frozen_zero_one_cost", "frozen_empirical_balanced", "revised_empirical", "hybrid"]
LABELS = ["LoRA Argmax", "Frozen 0–1 + cost", "Phase 5 Balanced", "Revised empirical", "Hybrid"]
COLORS = [BLUE, GREEN, OLD, "#bf8524", ORANGE]


def csv_rows(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=205)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#243447", "grid.color": "#e2e8f0",
                         "axes.edgecolor": "#9caabd", "text.color": "#17253a", "pdf.fonttype": 42})
    audit = read_json(RESULTS / "data_audit.json")["groups"]
    g = {name: row["all"] for name, row in audit.items()}
    loss = read_json(RESULTS / "loss_matrices.json")
    sweep = [r for r in csv_rows("alpha_lambda_sweep.csv") if r["cohort"] == "all"]
    frozen = read_json(ROOT / "configs/phase5_5_frozen_policy.json")
    historic = {r["policy"]: r for r in csv_rows("historical_metrics.csv") if r["scope"] == "macro"}
    dataset = {(r["scope"], r["policy"]): r for r in csv_rows("dataset_metrics.csv")}
    ci = {(r["policy"], r["metric"]): r for r in csv_rows("bootstrap_results.csv")
          if r["scope"] == "macro" and r["reference"] == "raw_argmax"}
    n = lambda k: g[k]["n"]

    fig, ax = figure("Where the successful Development examples went", P, width=10.6, height=5)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = {"origin": (.16, .80, f"Official Dev\n{n('original'):,}", BLUE),
             "old": (.49, .84, f"Phase 5 retained\n{n('phase5_retained'):,}  ·  0 EM successes", GRAY),
             "excluded": (.49, .60, f"Phase 5 excluded\n{n('phase5_excluded'):,}  ·  1,292 successes", GRAY),
             "reuse": (.49, .35, f"Train reuse\n{n('admitted_train'):,}  ·  in-sample", GREEN),
             "barrier": (.49, .10, f"Remain excluded\n{n('original')-n('revised'):,}  ·  protected", OLD),
             "final": (.83, .61, f"Revised Dev\n{n('revised'):,}  ·  mixed provenance", ORANGE)}
    from matplotlib.patches import FancyArrowPatch

    for a, b, start, end in (("origin","old",(.125,0),(-.135,0)), ("origin","excluded",(.125,-.035),(-.135,0)),
                             ("excluded","reuse",(.065,-.063),(.065,.063)), ("excluded","barrier",(-.13,-.04),(-.13,.04)),
                             ("old","final",(.13,-.02),(-.14,.037)), ("reuse","final",(.13,.02),(-.14,-.037))):
        x,y,*_ = boxes[a]
        u,v,*_ = boxes[b]
        ax.add_patch(FancyArrowPatch((x+start[0],y+start[1]),(u+end[0],v+end[1]), arrowstyle="-|>",
                                     mutation_scale=13, color="#7b8ca2", lw=1.4))
    for x,y,label,c in boxes.values():
        ax.text(x,y,label,va="center",ha="center",weight="bold",color=c,fontsize=10,
                bbox={"boxstyle":"round,pad=.63", "facecolor":"#f8fafc","edgecolor":c})
    save(fig, "01_development_selection_bias")

    fig, ax = figure("Observed success labels across Development rosters", P)
    cohorts = ["original", "phase5_retained", "phase5_excluded", "revised"]
    xpos = np.arange(4)
    labels = ("Original", "Phase 5 retained", "Phase 5 excluded", "Revised")
    bottom = np.zeros(4)
    for a,c in zip(("A","B","C","none"), (*STRATEGY_COLORS,"#e1e7ef")):
        counts = np.array([g[k]["observed_priority"].get(a,0) for k in cohorts])
        bars = ax.bar(xpos,counts,bottom=bottom,color=c,width=.63,label="No exact success" if a=="none" else a)
        inside = [f"{v:,}" if v>=120 else "" for v in counts]
        ax.bar_label(bars, labels=inside, label_type="center", fontsize=9, color="#152035")
        bottom += counts
    ax.set(xticks=xpos, xticklabels=labels, ylabel="Number of questions", ylim=(0,3500))
    ax.legend(frameon=False,ncols=4,loc="upper left")
    save(fig, "02_development_class_distribution")

    fig, ax = figure("How often all three strategies failed", P + " · Zero EM and zero F1 are separate thresholds")
    xpos = np.arange(4)
    for x,name,c,label in ((-.19,"all_em_zero_rate",BLUE,"All strategies EM = 0"),(.19,"all_f1_zero_rate",ORANGE,"All strategies F1 = 0")):
        bars=ax.bar(xpos+x,[100*g[k][name] for k in cohorts],.37,color=c,label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3,fontsize=9)
    ax.set(xticks=xpos,xticklabels=labels,ylabel="Share of questions (%)",ylim=(0,118))
    ax.legend(frameon=False,ncols=2,loc="upper left")
    ax.grid(axis="y")
    save(fig, "03_success_failure_distribution")

    fig, axes = figure("Regret changes when successful questions return",
                       P + " · A* in Phase 5 was pooled. Hybrid is on the normalized scale.",
                       width=11.9,height=4.55,columns=3)
    for ax,matrix,title,limit in zip(axes,(loss["phase5_router_empirical"]["matrix"],loss["revised_regret"]["matrix"],loss["hybrid"]),
                                    ("Phase 5 empirical router","Revised empirical","Frozen Hybrid"),
                                    (max(map(max,loss["revised_regret"]["matrix"])),)*2+(1,)):
        arr=np.array(matrix)
        im=ax.imshow(arr,cmap="Blues",vmin=0,vmax=limit)
        for i,j in np.ndindex(3,3):
            if title.startswith("Phase 5") and j==0:
                ax.add_patch(Rectangle((j-.5,i-.5),1,1,hatch="///",fill=False,edgecolor="#8294a9",alpha=.46))
            ax.text(j,i,f"{arr[i,j]:.3f}"+("*" if j==0 and title.startswith("Phase 5") else ""),
                    va="center",ha="center",fontsize=9,weight="bold",color="white" if arr[i,j]>.6*limit else "#17253a")
        ax.set(title=title,xticks=range(3),xticklabels=list("ABC"),yticks=range(3),yticklabels=list("ABC"),xlabel="Silver label")
        fig.colorbar(im,ax=ax,shrink=.68)
    axes[0].set_ylabel("Selected strategy")
    save(fig,"04_loss_matrix_comparison")

    alpha=sorted({float(r["alpha"]) for r in sweep})
    penalties=sorted({float(r["lambda"]) for r in sweep})
    point={(float(r["alpha"]),float(r["lambda"])):r for r in sweep}
    marked=frozen["routes"]["hybrid"]
    fig, axes = figure("Alpha–lambda grid on revised Development",
                       P+" · Grouped out-of-fold · ★ selected Hybrid",width=11.7,height=4.85,columns=2)
    for ax,metric,cmap,scale,title in zip(axes,("delta_f1","steps"),("RdBu","viridis"),(100,1),("Δ F1 vs Argmax (pp)","Mean Step")):
        matrix=np.array([[scale*float(point[a,p][metric]) for p in penalties] for a in alpha])
        limit=(dict(vmin=-max(abs(matrix.min()),abs(matrix.max())),vmax=max(abs(matrix.min()),abs(matrix.max())))
               if metric=="delta_f1" else {})
        im=ax.imshow(matrix,aspect="auto",cmap=cmap,**limit)
        ax.set(xticks=range(len(penalties)),xticklabels=[f"{p:g}" for p in penalties],
               yticks=range(len(alpha)),yticklabels=[f"{a:g}" for a in alpha],xlabel="λ",ylabel="α",title=title)
        ax.tick_params(axis="x", labelrotation=24, labelsize=9)
        ax.scatter(penalties.index(marked["lambda"]), alpha.index(marked["alpha"]), marker="*",s=180,
                   c="#f8bd55",edgecolor="#17253a",linewidth=.9)
        fig.colorbar(im,ax=ax,shrink=.84)
    save(fig,"05_alpha_lambda_heatmap")

    fig, ax=figure("Historical strategy selection",H)
    x=np.arange(len(METHODS))
    bottom=np.zeros(len(x))
    for a,c in zip("ABC",STRATEGY_COLORS):
        h=np.array([100*float(historic[p][f"share_{a}"]) for p in METHODS])
        b=ax.bar(x,h,width=.64,bottom=bottom,color=c,label=a)
        ax.bar_label(b,labels=[f"{t:.0f}%" if t>=9 else "" for t in h],label_type="center",fontsize=9,color="white")
        bottom+=h
    ax.set(xticks=x,xticklabels=LABELS,ylabel="Selected share (%)",ylim=(0,112))
    ax.legend(frameon=False,ncols=3,loc="upper left")
    save(fig,"06_strategy_selection")

    fig, ax=figure("Development accuracy–cost Pareto frontier",P+" · Accuracy is normalized answer containment")
    points={(float(r["steps"]),100*float(r["accuracy"])) for r in sweep}
    pareto=[]
    for pt in sorted(points,key=lambda v:(v[0],-v[1])):
        if not pareto or pt[1]>pareto[-1][1]:
            pareto.append(pt)
    ax.scatter(*zip(*points),color="#9badbd",label="Grid candidates",alpha=.65)
    ax.plot(*zip(*pareto),color=GREEN,marker="o",ms=4,label="Pareto frontier")
    for (a,p),label,c in [((0,0),"LoRA Argmax",BLUE),
                         ((1,frozen["routes"]["revised_empirical"]["lambda"]),"Revised empirical",COLORS[3]),
                         ((marked["alpha"],marked["lambda"]),"Hybrid",ORANGE)]:
        r=point[a,p]
        ax.scatter(float(r["steps"]),100*float(r["accuracy"]),color=c,edgecolor="white",s=100,label=label,zorder=5)
    ax.set(xlabel="Mean Step / question",ylabel="Accuracy (%)")
    ax.grid()
    ax.legend(frameon=False,fontsize=9)
    save(fig,"07_accuracy_cost_pareto")

    fig, axes=figure("Frozen Balanced, 0–1 and Hybrid",H,width=10.2,columns=2)
    for ax,metric,scale,unit in zip(axes,("f1","steps"),(100,1),("F1 (%)","Mean Step")):
        vals=[scale*float(historic[p][metric]) for p in METHODS]
        bars=ax.barh(np.arange(len(METHODS))[::-1],vals,color=COLORS)
        ax.bar_label(bars,fmt="%.2f",padding=5,fontsize=9)
        ax.set(xlabel=unit,yticks=np.arange(len(METHODS))[::-1],xlim=(0,max(vals)*1.15))
        ax.grid(axis="x")
    axes[0].set_yticklabels(LABELS)
    axes[1].set_yticklabels([])
    save(fig,"08_policy_comparison")

    fig, ax=figure("Where F1 changed versus Raw Argmax",H,width=10.3)
    keys=list(DATASETS)[:6]
    x=np.arange(len(keys))
    for shift,p,label,c in zip((-.23,0,.23),(METHODS[1],METHODS[2],METHODS[4]),
                               (LABELS[1],LABELS[2],LABELS[4]),(COLORS[1],COLORS[2],COLORS[4])):
        ax.bar(x+shift,[100*float(dataset[d,p]["delta_f1"]) for d in keys],.22,color=c,label=label)
    ax.axhline(0,color="#8294a9")
    ax.axhline(-1,color=BLUE,ls=":",lw=1,alpha=.65)
    ax.set(xticks=x,xticklabels=[DATASETS[d] for d in keys],ylabel="Δ F1 (percentage points)")
    ax.tick_params(axis="x",labelrotation=14)
    ax.legend(frameon=False,ncols=3,loc="lower left",bbox_to_anchor=(0,1))
    ax.grid(axis="y")
    save(fig,"09_dataset_f1_differences")

    fig, axes=figure("Paired policy differences versus LoRA Argmax",H+" · 2,000 bootstrap samples",
                     width=10.3,columns=2)
    y=np.arange(4)[::-1]
    for ax,metric,scale,unit in zip(axes,("f1","steps"),(100,1),("Δ F1 (pp)","Δ mean Step")):
        for row,p,c in zip(y,METHODS[1:],COLORS[1:]):
            r=ci[p,metric]
            ax.hlines(row,scale*float(r["lower95"]),scale*float(r["upper95"]),color=c,lw=2.4)
            ax.scatter(scale*float(historic[p][f"delta_{metric}"]),row,color=c,s=34,zorder=3)
        ax.axvline(0,color=GRAY,ls="--",lw=1)
        if metric=="f1":
            ax.axvline(-1,color=BLUE,ls=":",lw=1,label="−1 pp margin")
            ax.legend(frameon=False,fontsize=8)
        ax.set(xlabel=unit,yticks=y,ylim=(-.55,3.55))
    axes[0].set_yticklabels(LABELS[1:])
    axes[1].set_yticklabels([])
    save(fig,"10_paired_confidence_intervals")


if __name__=="__main__":
    main()
