"""Plot MC-LBG complexity and local-basis deviation from a MotionScale checkpoint."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flow3d.transforms import cont_6d_to_rmat  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of clusters to draw in the overview figure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint

    fine_rots = state["motion_bases.params.fine_rots"].float()
    fine_transls = state["motion_bases.params.fine_transls"].float()
    rotmats = cont_6d_to_rmat(fine_rots)
    identities = torch.eye(3).expand_as(rotmats)

    rotation_deviation = (rotmats - identities).flatten(-2).norm(dim=-1)
    translation_deviation = fine_transls.norm(dim=-1)
    local_deviation = (rotation_deviation + translation_deviation).mean(dim=1)

    num_clusters, num_frames = local_deviation.shape
    complexity = state.get("motion_bases.gate_complexity")
    if complexity is None:
        complexity = torch.full_like(local_deviation, float("nan"))
    else:
        complexity = complexity.float()

    gates = torch.full_like(local_deviation, float("nan"))
    thresholds = state.get("motion_bases.params.gate_thresholds")
    log_temperature = state.get("motion_bases.params.gate_log_temperature")
    if thresholds is not None and log_temperature is not None:
        gates = torch.sigmoid(
            torch.exp(log_temperature.float().clamp(-6.0, 4.0))[:, None]
            * (complexity - thresholds.float()[:, None])
        )

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "cluster_motion_curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "cluster_id",
                "frame",
                "local_basis_deviation",
                "motion_complexity",
                "gate_value",
            ]
        )
        for cluster_id in range(num_clusters):
            for frame in range(num_frames):
                writer.writerow(
                    [
                        cluster_id,
                        frame,
                        f"{local_deviation[cluster_id, frame].item():.8g}",
                        f"{complexity[cluster_id, frame].item():.8g}",
                        f"{gates[cluster_id, frame].item():.8g}",
                    ]
                )

    ranking = local_deviation.mean(dim=1)
    if torch.isfinite(gates).any():
        ranking = ranking + gates.nan_to_num().mean(dim=1)
    selected = torch.argsort(ranking, descending=True)[: args.top_k].numpy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for cluster_id in selected:
        label = f"cluster {cluster_id}"
        axes[0].plot(local_deviation[cluster_id].numpy(), label=label)
        axes[1].plot(gates[cluster_id].numpy(), label=label)

    axes[0].set_ylabel("Local basis deviation")
    axes[0].set_title("MC-LBG temporal diagnostics")
    axes[1].set_ylabel("Gate value")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(ncol=2, fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.tight_layout()
    figure_path = args.output / "motion_complexity_curves.png"
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)

    print(f"Saved CSV: {csv_path}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
