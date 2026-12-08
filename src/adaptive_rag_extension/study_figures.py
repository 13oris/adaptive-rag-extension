"""Publication exports for the frozen CPU study."""
import numpy as np


def plot(directory, output, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    model = config["primary_model"]
    main = config["primary_budget"]
    table = output["metrics"]
    palette = {"proposed_bc": "#006a70", "posterior_a": "#7e477e", "mixture": "#737373",
               "mba_reward": "#ad542a", "budget_oracle": "#1c4077"}
    labels = {"proposed_bc": "Method B+C", "posterior_a": "Posterior + cost", "mixture": "Fixed mixture",
              "mba_reward": "MBA-style Ridge", "budget_oracle": "EM budget oracle"}
    symbols = {"proposed_bc": "o", "posterior_a": "s", "mixture": "D", "mba_reward": "^", "budget_oracle": "x"}

    def save(fig, name):
        for suffix in ("png", "svg", "pdf"):
            fig.savefig(directory / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
        plt.close(fig)

    def line_plot(metric, x, name):
        fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
        for policy, color in palette.items():
            if policy == "budget_oracle" and metric == "f1":
                continue
            rows = sorted((r for r in table if r["model"] == model and r["scope"] == "macro"
                           and r["policy"] == policy and r["budget"] is not None), key=lambda r: r["budget"])
            ax.plot([r[x] for r in rows], [100*r[metric] for r in rows], color=color, marker=symbols[policy],
                    linestyle="--" if policy == "budget_oracle" else "-", label=labels[policy])
            for row in rows:
                if row["budget"] == main and policy == "proposed_bc":
                    ax.scatter(row[x], 100*row[metric], edgecolors=color, facecolors="none", s=130, zorder=5)
        ax.axvline(main, color="#a0a0a0", lw=0.9, ls=":")
        ax.set(xlabel="Requested steps per question" if x == "budget" else "Realized retrieval-and-generate steps per question",
               ylabel="Exact Match (%)" if metric == "exact_match" else "Token F1 (%)")
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, fontsize=9, ncol=2)
        save(fig, name)

    line_plot("exact_match", "budget", "budget_vs_em")
    line_plot("exact_match", "retrieval_steps", "em_vs_realized_steps")
    line_plot("f1", "retrieval_steps", "f1_vs_realized_steps")
    fig, ax = plt.subplots(figsize=(6.8, 4.1), layout="constrained")
    rows = [r for r in output["frontier"] if r["model"] == model and r["metric"] == "exact_match"]
    ax.scatter([r["retrieval_steps"] for r in rows], [100*r["exact_match"] for r in rows], s=13, color="#9eb2b3", label="Frozen policies")
    frontier = sorted({(r["retrieval_steps"], 100*r["exact_match"]) for r in rows if r["nondominated"]})
    if frontier:
        x, y = zip(*frontier)
        ax.plot(x, y, color="#006a70", marker="o", label="Nondominated test points")
    ax.set(xlabel="Realized steps per question", ylabel="Exact Match (%)")
    ax.legend(frameon=False)
    save(fig, "pareto_frontier")

    matrix_rows = [r for r in output["confusion"] if r["model"] == model]
    for metric, n_cols, name, xlabel in [
        ("n_optimal", 4, "complexity_vs_optimal_arm", "Lowest-cost correct strategy"),
        ("n_silver", 3, "clean_classifier_confusion", "Released-outcome complexity label"),
    ]:
        matrix = np.array([r[metric] for r in matrix_rows if r[metric] is not None]).reshape(3, n_cols)
        fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
        image = ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=range(n_cols), xticklabels=["A", "B", "C", "None"][:n_cols],
               yticks=range(3), yticklabels=["A", "B", "C"], xlabel=xlabel, ylabel="Clean classifier prediction")
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > .6 * matrix.max() else "#15242e")
        fig.colorbar(image, ax=ax, label="Questions")
        save(fig, name)

    matrix = np.array([r["loss"] for r in output["loss_matrices"] if r["model"] == model]).reshape(3, 3)
    fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
    ax.set(xticks=range(3), xticklabels=list("ABC"), yticks=range(3), yticklabels=list("ABC"),
           xlabel="Candidate strategy", ylabel="Train outcome-derived class")
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white" if matrix[i, j] > .63 else "#142532")
    fig.colorbar(im, ax=ax, label="Smoothed error probability")
    save(fig, "asymmetric_loss")

    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    ax.plot([0, 1], [0, 1], ls=":", color="#737373")
    for task, color in [("classifier_raw", "#7e477e"), ("classifier_calibrated", "#006a70")]:
        rows = [r for r in output["reliability"] if r["model"] == model and r["task"] == task]
        ax.plot([r["mean_probability"] for r in rows], [r["observed_rate"] for r in rows],
                "o-", color=color, label=task.replace("classifier_", "").capitalize())
    ax.set(xlabel="Mean confidence", ylabel="Observed label accuracy", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    save(fig, "calibration_reliability")

    fig, ax = plt.subplots(figsize=(5.8, 3.7), layout="constrained")
    rows = [r for r in output["uncertainty_regret"] if r["model"] == model and r["feature"] == "entropy"]
    ax.plot([r["mean_feature"] for r in rows], [100*r["regret"] for r in rows], color="#006a70", marker="o")
    ax.scatter([r["mean_feature"] for r in rows], [100*r["regret"] for r in rows],
               s=[8+4*np.sqrt(r["n"]) for r in rows], alpha=.5, color="#006a70")
    ax.set(xlabel="Calibrated classifier entropy (nats)", ylabel="Avoidable EM loss (%)")
    save(fig, "entropy_vs_regret")

    for scope, groups, selector in [
        ("per_dataset", config["datasets"], lambda r, g: r["model"] == model and r["scope"] == g),
        ("per_model", config["models"], lambda r, g: r["model"] == g and r["scope"] == "macro"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
        for j, policy in enumerate(("proposed_bc", "posterior_a", "mba_reward", "mixture")):
            values = [next(r for r in table if selector(r, g) and r["policy"] == policy and r["budget"] == main)["exact_match"]
                      for g in groups]
            ax.bar(np.arange(len(groups)) + .19*(j-1.5), np.array(values)*100, .18,
                   color=palette[policy], label=labels[policy])
        ax.set(xticks=np.arange(len(groups)), xticklabels=groups, ylabel="Exact Match at requested cap 1.0 (%)")
        ax.tick_params(axis="x", labelrotation=20)
        ax.legend(frameon=False, ncol=2)
        save(fig, scope)

    names = ["proposed_bc", "constant_c", "f1_target", "posterior_a", "posterior_raw", "posterior_symmetric",
             "hard_common", "simple_cost", "mba_reward", "mixture"]
    display = ["Method B+C", "Average C cost", "F1 target", "Calibrated posterior", "Raw posterior",
               "Symmetric class loss", "Hard class + shared cost", "Hard class + class cost", "MBA-style Ridge", "Fixed mixture"]
    results = [next(r for r in table if r["model"] == model and r["scope"] == "macro"
                    and r["policy"] == name and r["budget"] == main) for name in names]
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    colors = ["#ad542a" if r["budget_violation"] > 1e-10 else "#006a70" for r in results]
    ax.barh(display[::-1], [100*r["exact_match"] for r in results[::-1]], color=colors[::-1])
    ax.set(xlabel="Exact Match (%)", xlim=(0, 50))
    for i, r in enumerate(results[::-1]):
        ax.text(100*r["exact_match"]+.4, i, f"{r['retrieval_steps']:.3f} steps", va="center", fontsize=8)
    save(fig, "ablation")
