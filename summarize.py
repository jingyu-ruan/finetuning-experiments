import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CONDITIONS = [
    ("full", "full", None, "Full FT", "#345784"),
    ("lora-r64", "lora", 64, "LoRA r=64", "#147f76"),
    ("qlora-r64", "qlora", 64, "QLoRA r=64", "#a65b22"),
    ("lora-r16", "lora", 16, "LoRA r=16", "#835299"),
]


def read_runs(directory):
    runs = []
    for name, method, rank, label, color in CONDITIONS:
        run = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        if (run["method"], run["rank"]) != (method, rank):
            raise ValueError(f"Incorrect method or rank in {name}.json")
        runs.append((label, color, run))

    reference = runs[0][2]
    adapter_rate = runs[1][2]["learning_rate"]
    for label, _, run in runs:
        if run["rank"] is not None and run["learning_rate"] != adapter_rate:
            raise ValueError(f"{label} has a different adapter learning rate")
        for key in ("protocol", "base_parameters", "evaluation_row_ids", "train_input_tokens"):
            if run[key] != reference[key]:
                raise ValueError(f"{label} differs from full fine-tuning in {key}")
        train_ids = [step["row_id"] for step in run["trace"]]
        if train_ids != [step["row_id"] for step in reference["trace"]]:
            raise ValueError(f"{label} has a different training order")
        if set(train_ids).intersection(run["evaluation_row_ids"]):
            raise ValueError(f"{label} has overlapping training and evaluation rows")
    return runs


def write_csv(directory, runs):
    summaries = []
    for label, _, run in runs:
        summaries.append({
            "condition": label,
            "before_eval_loss": round(run["before"]["loss"], 5),
            "after_eval_loss": round(run["after"]["loss"], 5),
            "before_perplexity": round(run["before"]["perplexity"], 5),
            "after_perplexity": round(run["after"]["perplexity"], 5),
            "trainable_parameters": run["trainable_parameters"],
            "train_seconds": round(run["train_seconds"], 3),
            "train_input_tokens_per_second": round(run["train_input_tokens"] / run["train_seconds"], 3),
            "process_peak_rss_mib": (
                None if run["process_peak_rss_mib"] is None else round(run["process_peak_rss_mib"], 2)
            ),
            "gpu_peak_allocated_mib": run["gpu_peak_allocated_mib"],
        })
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)


def plot_comparison(directory, runs):
    labels, colors, data = zip(*runs)
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    figure.suptitle("TinyLlama 1.1B fine-tuning on Alpaca", fontsize=16)
    gpu = data[0]["protocol"]["device"] == "cuda"
    memory_key = "gpu_peak_allocated_mib" if gpu else "process_peak_rss_mib"
    memory_title = "Peak allocated CUDA memory (MiB)" if gpu else "Peak process RAM (MiB)"
    base = data[0]["before"]["perplexity"]

    panels = [
        ("Held-out response perplexity", [r["after"]["perplexity"] for r in data], "{:.2f}"),
        ("Training time (seconds)", [r["train_seconds"] for r in data], "{:.1f}"),
        (memory_title, [r[memory_key] for r in data], "{:,.0f}"),
        ("Trainable parameters (millions)", [r["trainable_parameters"] / 1e6 for r in data], "{:,.2f}"),
    ]
    for index, (ax, (title, values, fmt)) in enumerate(zip(axes.flat, panels)):
        bars = ax.bar(labels, values, color=colors, width=0.6)
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if index == 3:
            ax.set_yscale("log")
            ax.set_ylim(min(values) * 0.5, max(values) * 2.2)
            ax.set_title(title + " · log scale", loc="left")
        else:
            ceiling = max(*values, base) if index == 0 else max(values)
            ax.set_ylim(0, ceiling * 1.28)
        ax.bar_label(bars, labels=[fmt.format(value) for value in values], padding=4)
        if index == 0:
            ax.axhline(base, linestyle="--", linewidth=1, color="#344252", label="Pretrained")
            ax.legend(loc="upper right", frameon=False, fontsize=8)
    figure.savefig(directory / "comparison.png", dpi=170)
    plt.close(figure)


def plot_training(directory, runs):
    figure, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    window = 8
    for label, color, run in runs:
        losses = [step["loss"] for step in run["trace"]]
        averages = [
            sum(losses[max(0, index + 1 - window):index + 1]) / min(index + 1, window)
            for index in range(len(losses))
        ]
        ax.plot(range(1, len(losses) + 1), averages, label=label, color=color, linewidth=1.6)
    ax.set(
        title="Training response loss",
        xlabel="Optimizer step",
        ylabel=f"Trailing {window}-step mean NLL",
    )
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    figure.savefig(directory / "training-loss.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Validate and summarize four completed runs.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs = read_runs(args.directory)
    write_csv(args.directory, runs)
    plot_comparison(args.directory, runs)
    plot_training(args.directory, runs)


if __name__ == "__main__":
    main()
