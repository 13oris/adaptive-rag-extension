import argparse
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.baselines import adaptive_rows, aggregate, compare, paper_values
from adaptive_rag_extension.io import read_json, read_lines, write_csv


def plot(comparison, directory):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    cells = [row for row in comparison if row["dataset"] == "macro" and row["metric"] == "f1"
             and row["strategy"] in ("A", "B", "C")]
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True, layout="constrained")
    for model, axis in zip(("flan_t5_xl", "flan_t5_xxl", "gpt"), axes, strict=True):
        selected = [row for row in cells if row["model"] == model]
        axis.bar([0, 1, 2], [row["reproduced_value"] for row in selected], color="#287b76", width=0.55)
        axis.scatter([0, 1, 2], [row["paper_value"] for row in selected], color="#a34d28",
                     marker="D", zorder=3, label="Paper")
        axis.set_xticks([0, 1, 2], ["A", "B", "C"])
        axis.set_title({"flan_t5_xl": "FLAN-T5-XL", "flan_t5_xxl": "FLAN-T5-XXL", "gpt": "GPT-3.5"}[model])
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Test macro F1 (%)")
    axes[-1].legend(frameon=False)
    fig.savefig(directory / "baseline_f1.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compute fixed-policy and optional adaptive replay metrics.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--figures", type=Path, default=ROOT / "results/figures")
    parser.add_argument("--routes", type=Path, nargs="+")
    parser.add_argument("--routes-kind", choices=("checkpoint", "historical"), default="checkpoint")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    rows = list(read_lines(args.data_root / "processed/replay.jsonl.gz"))
    if args.routes:
        rows.extend(adaptive_rows(rows, (row for path in args.routes for row in read_lines(path))))
    audit = read_json(args.tables / "alignment_audit.json")
    aggregates = aggregate(rows, audit, args.routes_kind)
    published = paper_values(ROOT / "research/paper_tables.tsv")
    split = read_json(ROOT / "configs/experiments.json")["paper_comparison_split"]
    comparison = compare(published, aggregates, split)
    write_csv(args.tables / "baseline_metrics.csv", list(aggregates.values()))
    write_csv(args.tables / "paper_comparison.csv", comparison)
    if not args.no_figure:
        plot(comparison, args.figures)
    print(f"Evaluated {len(aggregates)} split/model/dataset/strategy groups")
    print(f"Paper comparison: {sum(row['reproduced_value'] is not None for row in comparison)} available of {len(comparison)} cells")


if __name__ == "__main__":
    main()
