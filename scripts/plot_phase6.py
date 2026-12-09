"""Render the Phase 5/6 aggregate files as publication-ready PNG and PDF figures."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from _common import ROOT
from adaptive_rag_extension.io import read_json

PHASE5 = ROOT / "results/phase5"
PHASE6 = ROOT / "results/phase6"
DEST = PHASE6 / "figures"
REFERENCE = "Historical FLAN-T5-XL replay · 3,000 previously observed questions"
DEVELOPMENT = "Development cross-validation · 1,707 questions · 6 datasets"
BLUE = "#245b91"
ORANGE = "#bc521d"
GRAY = "#68778a"
GREEN = "#366f66"
ARMS = ("A", "B", "C")
STRATEGY_COLORS = ("#9eacbd", "#448b80", "#8865ab")
NAMES = {
    "fixed_A": "Fixed A", "fixed_B": "Fixed B", "fixed_C": "Fixed C",
    "raw_argmax": "LoRA Argmax", "balanced": "Balanced", "quality": "Quality",
    "efficiency": "Efficiency", "zero_one_cost": "0–1 + cost", "empirical_lambda_zero": "Empirical, λ = 0",
    "empirical_cost": "Empirical + cost", "shrinkage_cost": "Shrinkage + cost",
    "calibrated_cost": "Calibrated + cost", "budget_fixed_mixture": "Budget fixed mixture",
    "budget_random": "Budget random A/C", "uniform_random": "Uniform random",
    "probability_shuffled": "Shuffled posteriors", "oracle": "Oracle",
}
DATASETS = {"squad": "SQuAD", "nq": "Natural Questions", "trivia": "TriviaQA",
            "musique": "MuSiQue", "hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiMultiHopQA",
            "single_hop": "Single-hop", "multi_hop": "Multi-hop"}


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def figure(title, subtitle, *, width=8.6, height=4.9, columns=1):
    fig, axes = plt.subplots(1, columns, figsize=(width, height), layout="constrained")
    fig.suptitle(title, x=.03, ha="left", weight="bold", fontsize=18)
    fig.supxlabel(subtitle, ha="left", x=.033, fontsize=9, color="#526277")
    for ax in np.atleast_1d(axes):
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    fig.savefig(DEST / f"{name}.png", dpi=210)
    fig.savefig(DEST / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def annot_bars(ax, bars, decimals=1):
    ax.bar_label(bars, fmt=f"%.{decimals}f", padding=3, fontsize=8, color="#243447")


def color(policy):
    return BLUE if policy == "raw_argmax" else ORANGE if policy in {
        "balanced", "quality", "efficiency", "empirical_cost", "shrinkage_cost", "calibrated_cost"} else GRAY


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#243447",
                         "axes.edgecolor": "#9caabd", "text.color": "#17253a", "grid.color": "#e2e8f0",
                         "xtick.color": "#31445c", "ytick.color": "#31445c", "pdf.fonttype": 42})
    loss = read_json(PHASE5 / "loss_matrix.json")
    costs = read_json(PHASE5 / "cost_vectors.json")
    frozen = read_json(ROOT / "configs/phase6_frozen_policy.json")
    sweep = rows(PHASE5 / "lambda_sweep.csv")
    macro = {r["policy"]: r for r in rows(PHASE6 / "offline_metrics.csv") if r["scope"] == "macro"}
    dataset = {(r["scope"], r["policy"]): r for r in rows(PHASE6 / "offline_dataset_metrics.csv")}
    intervals = {(r["scope"], r["policy"], r["metric"]): r for r in rows(PHASE6 / "bootstrap_results.csv")
                 if r["reference"] == "raw_argmax"}
    v = lambda mapping, key: float(mapping[key])
    main_policies = ("fixed_A", "fixed_B", "fixed_C", "raw_argmax", "balanced", "oracle")
    with (PHASE6 / "presentation_table.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["policy", "n", "em_percent", "f1_percent", "mean_step",
                         "delta_f1_pp_vs_argmax", "step_saving_percent_vs_argmax"])
        for policy in ("raw_argmax", "balanced", "fixed_B", "zero_one_cost", "oracle"):
            m = macro[policy]
            label = "Budget-matched Fixed B" if policy == "fixed_B" else NAMES[policy]
            writer.writerow([label, m["n"], f"{100*v(m, 'em'):.2f}", f"{100*v(m, 'f1'):.2f}",
                             f"{v(m, 'steps'):.3f}", f"{100*v(m, 'delta_f1'):.2f}",
                             f"{100*v(m, 'step_saving_rate'):.2f}"])
    fig, axes = figure("Regret loss by selected strategy and proxy class",
                       "Development · A has no observed class-conditional regret. Hatched entries are pooled imputations.",
                       width=11.1, height=4.35, columns=3)
    for ax, key, title in zip(axes, ("zero_one", "empirical", "shrinkage"),
                              ("0–1 loss", "Empirical routing", f"Shrinkage routing (k={loss['shrinkage_pseudo_count']})")):
        arr = np.array(loss[key]["matrix"])
        limit = 1.0 if key == "zero_one" else .14
        image = ax.imshow(arr, cmap="Blues", vmin=0, vmax=limit)
        ax.set(xticks=range(3), xticklabels=ARMS, yticks=range(3), yticklabels=ARMS, xlabel="Silver label", title=title)
        for i, j in np.ndindex(3, 3):
            if j == 0 and key != "zero_one":
                ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, hatch="///", fill=False, edgecolor="#8294a9", alpha=.48))
            ax.text(j, i, f"{arr[i,j]:.3f}" if key != "zero_one" else str(int(arr[i,j])),
                    ha="center", va="center", weight="bold", color="white" if arr[i,j] > .64 * limit else "#17253a")
        fig.colorbar(image, ax=ax, shrink=.70)
    axes[0].set_ylabel("Selected strategy")
    save(fig, "01_loss_matrix")

    fig, ax = figure("Strategy costs relative to multi-step",
                     "Step proxy uses Offline Dev (n=1,707). Tokens and latency use MuSiQue MPS Dev (n=30).")
    x = np.arange(3)
    for shift, (kind, title, c) in enumerate((("offline_steps", "Offline Step", BLUE), ("mps_tokens", "MPS tokens", GREEN),
                                               ("mps_latency", "MPS latency", ORANGE))):
        annot_bars(ax, ax.bar(x + (shift-1)*.25, costs[kind]["normalized"], width=.24, color=c, label=title), 3)
    ax.set(xticks=x, xticklabels=("A · No retrieval", "B · Single-step", "C · Multi-step"), ylabel="Cost relative to C",
           ylim=(0, 1.22))
    ax.legend(frameon=False, ncols=3, loc="upper left")
    ax.grid(axis="y")
    save(fig, "02_strategy_cost")

    fig, ax = figure("Answer quality by routing policy", REFERENCE)
    x = np.arange(len(main_policies))
    for shift, metric in ((-.19, "em"), (.19, "f1")):
        bars = ax.bar(x+shift, [100*v(macro[p], metric) for p in main_policies], .37,
                      color=[color(p) for p in main_policies], alpha=.45 if metric == "em" else 1,
                      label=metric.upper())
        annot_bars(ax, bars)
    ax.set(xticks=x, xticklabels=[NAMES[p] for p in main_policies], ylabel="Score (%)", ylim=(0, 64))
    ax.legend(frameon=False, loc="upper left", ncols=2)
    ax.grid(axis="y")
    save(fig, "03_em_f1_comparison")

    fig, ax = figure("Mean Step by routing policy", REFERENCE + " · Step is an offline cost proxy")
    x = np.arange(len(main_policies))
    annot_bars(ax, ax.bar(x, [v(macro[p], "steps") for p in main_policies], .63,
                         color=[color(p) for p in main_policies]), 2)
    ax.set(xticks=x, xticklabels=[NAMES[p] for p in main_policies], ylabel="Mean Step / question", ylim=(0, 5.3))
    ax.grid(axis="y")
    save(fig, "04_mean_step")

    selected = frozen["policies"]["balanced"]
    shrink_k = str(frozen["ablation_shrinkage"])
    show = {family: [r for r in sweep if r["kind"] == family and
                     ("shrinkage" not in family or r["shrinkage"] == shrink_k)]
            for family in ("empirical", "shrinkage", "zero_one", "calibrated_empirical")}
    ticks = list(map(float, [r["lambda"] for r in show["empirical"]]))
    strings = [f"{t:g}" for t in ticks]
    x = np.arange(len(ticks))
    for metric, no, title, unit in (("f1", "05", "F1 over the lambda grid", "F1 (%)"),
                                     ("steps", "06", "Step cost over the lambda grid", "Mean Step / question")):
        fig, ax = figure(title, DEVELOPMENT + " · Dataset macro average")
        styles = [("empirical", "Empirical", ORANGE, "-"), ("shrinkage", "Shrinkage", GREEN, "--"),
                  ("zero_one", "0–1 loss", GRAY, ":"), ("calibrated_empirical", "Calibrated empirical", "#8d6ea3", "-.")]
        scale = 100 if metric == "f1" else 1
        for family, label, c, line in styles:
            ax.plot(x, [scale*v(r, metric) for r in show[family]], color=c, ls=line, marker="o", ms=3, label=label)
        baseline = scale * v(sweep[0], metric)
        ax.axhline(baseline, color=BLUE, lw=1.2, alpha=.7, label="LoRA Argmax")
        if metric == "f1":
            ax.axhline(baseline-1, color=BLUE, lw=1.1, ls=":", label="Argmax −1 pp")
        ax.axvline(ticks.index(selected["lambda"]), color=ORANGE, alpha=.35)
        ax.set(xticks=x, xticklabels=strings, xlabel="λ (grid values)", ylabel=unit)
        ax.legend(loc="best", ncols=2, frameon=False, fontsize=8)
        ax.grid(axis="y")
        save(fig, f"{no}_lambda_{metric}")

    fig, ax = figure("Routing distribution over the lambda grid", DEVELOPMENT + " · Raw empirical loss")
    shares = np.array([[100*v(r, f"share_{a}") for a in ARMS] for r in show["empirical"]]).T
    ax.stackplot(x, shares, labels=ARMS, colors=STRATEGY_COLORS)
    ax.axvline(ticks.index(selected["lambda"]), color="#111827", ls="--", lw=1.2)
    ax.set(xticks=x, xticklabels=strings, xlabel="λ (grid values)", ylabel="Share of questions (%)", ylim=(0, 100))
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    save(fig, "07_lambda_strategy_distribution")

    fig, ax = figure("Development quality–cost Pareto frontier", DEVELOPMENT + " · Raw empirical and shrinkage candidates")
    values = {(v(r, "steps"), 100*v(r, "f1")) for r in sweep if r["kind"] in ("empirical", "shrinkage")}
    frontier = []
    for point in sorted(values, key=lambda pair: (pair[0], -pair[1])):
        if not frontier or point[1] > frontier[-1][1]:
            frontier.append(point)
    ax.scatter(*zip(*values), color="#9aafbd", s=30, alpha=.5, label="Candidates")
    ax.plot(*zip(*frontier), color=GREEN, marker="o", ms=4, label="Pareto frontier")
    for p in ("raw_argmax", "balanced", "quality"):
        r = sweep[0] if p == "raw_argmax" else frozen["policies"][p]
        ax.scatter(v(r, "steps"), 100*v(r, "f1"), c=color(p), s=79, marker={"balanced":"D","quality":"^"}.get(p,"s"),
                   label=NAMES[p], zorder=4)
    ax.axhline(100*v(sweep[0], "f1")-1, c=BLUE, ls=":", alpha=.58, label="Argmax −1 pp")
    ax.set(xlabel="Mean Step / question", ylabel="F1 (%)")
    ax.grid()
    ax.legend(frameon=False, ncols=2, fontsize=8)
    save(fig, "08_pareto_frontier")

    for no, ds, title in (("09", list(DATASETS)[:6], "Dataset-level quality and Step"),
                           ("10", ["single_hop", "multi_hop"], "Single-hop and multi-hop results")):
        fig, axes = figure(title, REFERENCE, width=11, columns=2)
        positions = np.arange(len(ds))
        for ax, metric, label in zip(axes, ("f1", "steps"), ("F1 (%)", "Mean Step / question")):
            scale = 100 if metric == "f1" else 1
            for shift, p in ((-.19, "raw_argmax"), (.19, "balanced")):
                ax.bar(positions+shift, [scale*v(dataset[d,p], metric) for d in ds], .37, color=color(p), label=NAMES[p])
            ax.set(xticks=positions, xticklabels=[DATASETS[d] for d in ds], ylabel=label)
            ax.tick_params(axis="x", rotation=26 if no == "09" else 0, labelsize=9)
            ax.grid(axis="y")
        axes[0].set_ylim(0, axes[0].get_ylim()[1]*1.14)
        axes[0].legend(frameon=False, loc="upper left", ncols=2, fontsize=9)
        save(fig, f"{no}_{'dataset_comparison' if no=='09' else 'single_multi_hop'}")

    fig, axes = figure("Ablation and budget controls", REFERENCE, columns=2, width=10.4, height=5.8)
    ablations = ["raw_argmax", "zero_one_cost", "empirical_lambda_zero", "empirical_cost", "shrinkage_cost",
                 "calibrated_cost", "budget_fixed_mixture", "budget_random", "probability_shuffled", "balanced"]
    ys = np.arange(len(ablations))[::-1]
    for ax, metric, suffix, scale in zip(axes, ("f1", "steps"), ("F1 (%)", "Mean Step"), (100, 1)):
        ax.barh(ys, [scale*v(macro[p], metric) for p in ablations], color=[color(p) for p in ablations])
        ax.set(xlabel=suffix, yticks=ys)
        ax.grid(axis="x")
    axes[0].set_yticklabels([NAMES[p] for p in ablations])
    axes[1].set_yticklabels([])
    save(fig, "11_ablation")

    fig, ax = figure("Which questions changed strategy?", REFERENCE + " · Raw Argmax → Balanced")
    transition = np.array([[int(r[a]) for a in ARMS] for r in rows(PHASE6 / "strategy_transition.csv")])
    im = ax.imshow(transition, cmap="Oranges", vmin=0)
    for i,j in np.ndindex(3,3):
        ax.text(j, i, f"{transition[i,j]:,}", color="white" if transition[i,j] > .55*transition.max() else "#17253a",
                ha="center", va="center", weight="bold")
    ax.set(xticks=range(3), xticklabels=ARMS, yticks=range(3), yticklabels=ARMS, xlabel="Balanced", ylabel="Raw Argmax")
    fig.colorbar(im, ax=ax, shrink=.8, label="Questions")
    save(fig, "12_strategy_transition")

    fig, axes = figure("Paired differences versus LoRA Argmax", REFERENCE + " · 2,000 stratified bootstrap replicates",
                       width=10.2, columns=2)
    shown = ["zero_one_cost", "quality", "balanced", "budget_random"]
    ys = np.arange(len(shown))[::-1]
    for ax, metric, delta, unit, scale in zip(axes, ("f1","steps"), ("delta_f1","delta_steps"),
                                                   ("Δ F1 (percentage points)", "Δ mean Step"), (100, 1)):
        for y,p in zip(ys,shown):
            point = scale*v(macro[p], delta)
            limits = intervals["macro", p, metric]
            lo, hi = scale*v(limits, "lower95"), scale*v(limits, "upper95")
            ax.hlines(y, lo, hi, color=color(p), lw=2)
            ax.scatter(point, y, color=color(p), zorder=3)
        ax.axvline(0, c="#8294a9", ls="--")
        if metric == "f1":
            ax.axvline(-1, c=BLUE, ls=":", label="−1 pp margin")
            ax.legend(frameon=False, fontsize=8)
        ax.set(xlabel=unit, yticks=ys, ylim=(-.55, len(shown)-.45))
    axes[0].set_yticklabels([NAMES[p] for p in shown])
    axes[1].set_yticklabels([])
    save(fig, "13_paired_ci")

    fig, ax = figure("F1 gap to the per-question Oracle", REFERENCE + " · Oracle selects from all three cached answers")
    shown = ["fixed_A","fixed_B","fixed_C","raw_argmax","balanced","quality","oracle"]
    ys = np.arange(len(shown))[::-1]
    vals = [100*v(macro[p], "regret") for p in shown]
    annot_bars(ax, ax.barh(ys, vals, color=[color(p) for p in shown]), 2)
    ax.set(xlabel="Oracle F1 minus policy F1 (percentage points)", yticks=ys, yticklabels=[NAMES[p] for p in shown],
           xlim=(0, max(vals)*1.15))
    ax.grid(axis="x")
    save(fig, "14_oracle_gap")


if __name__ == "__main__":
    main()
