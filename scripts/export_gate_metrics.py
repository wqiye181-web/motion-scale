"""Export MC-LBG gate curves and summary training metrics from TensorBoard."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


GATE_TAGS = (
    "gate/activation",
    "gate/activation_min",
    "gate/activation_max",
    "gate/complexity",
    "gate/threshold",
    "gate/temperature",
)
EXTRA_TAGS = ("train/loss", "train/psnr")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.run_dir / "gate_report"
    output_dir.mkdir(parents=True, exist_ok=True)

    events = EventAccumulator(str(args.run_dir))
    events.Reload()
    available = set(events.Tags()["scalars"])
    tags = [tag for tag in (*GATE_TAGS, *EXTRA_TAGS) if tag in available]
    series = {tag: events.Scalars(tag) for tag in tags}

    with open(output_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("tag", "step", "value"))
        for tag, values in series.items():
            for value in values:
                writer.writerow((tag, value.step, value.value))

    fig, ax = plt.subplots(figsize=(9, 5))
    for tag in GATE_TAGS:
        if tag not in series:
            continue
        values = series[tag]
        ax.plot(
            [value.step for value in values],
            [value.value for value in values],
            label=tag.removeprefix("gate/"),
            linewidth=1.4,
        )
    ax.set_xlabel("training step")
    ax.set_ylabel("gate metric")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gate_curves.png", dpi=180)
    plt.close(fig)
    print(output_dir / "gate_curves.png")


if __name__ == "__main__":
    main()
