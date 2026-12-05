"""Evaluate official-protocol DyCheck/iPhone novel view synthesis results.

This is the NVS-only portion of Shape-of-Motion's evaluate_iphone.py. It reads
the official train/val splits, compares rendered RGB against held-out val RGB,
and computes metrics only inside the provided covisible regions.
"""

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from tqdm import tqdm

from flow3d.metrics import mLPIPS, mPSNR, mSSIM


def evaluate_sequence(data_dir: Path, result_dir: Path) -> dict[str, float]:
    with open(data_dir / "splits" / "val.json") as f:
        val_names = json.load(f)["frame_names"]

    val_imgs = np.stack(
        [iio.imread(data_dir / "rgb" / "1x" / f"{name}.png") for name in val_names]
    )[..., :3]
    covisibles = np.stack(
        [
            iio.imread(
                data_dir
                / "flow3d_preprocessed"
                / "covisible"
                / "1x"
                / "val"
                / f"{name}.png"
            )
            for name in val_names
        ]
    )
    pred_imgs = np.stack(
        [iio.imread(result_dir / "rgb" / f"{name}.png") for name in val_names]
    )[..., :3]
    if pred_imgs.shape != val_imgs.shape:
        raise ValueError(
            f"Prediction shape {pred_imgs.shape} does not match target {val_imgs.shape}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    psnr_metric = mPSNR().to(device)
    ssim_metric = mSSIM().to(device)
    lpips_metric = mLPIPS().to(device)
    for target, pred, mask in tqdm(
        zip(val_imgs, pred_imgs, covisibles),
        total=len(val_names),
        desc="evaluating NVS",
    ):
        target = torch.from_numpy(target).to(device) / 255.0
        pred = torch.from_numpy(pred).to(device) / 255.0
        mask = torch.from_numpy(mask).to(device) / 255.0
        psnr_metric.update(target, pred, mask)
        ssim_metric.update(target[None], pred[None], mask[None])
        lpips_metric.update(target[None], pred[None], mask[None])

    return {
        "psnr": psnr_metric.compute().item(),
        "ssim": ssim_metric.compute().item(),
        "lpips": lpips_metric.compute().item(),
        "num_frames": len(val_names),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--result_dir", type=Path, required=True)
    parser.add_argument("--seq_names", nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results = {}
    for seq_name in args.seq_names:
        seq_data_dir = args.data_dir / seq_name
        result_candidates = (
            args.result_dir / seq_name / "results",
            args.result_dir / "results",
            args.result_dir / seq_name,
            args.result_dir,
        )
        seq_result_dir = next(
            (candidate for candidate in result_candidates if candidate.exists()),
            None,
        )
        if seq_result_dir is None:
            raise FileNotFoundError(f"Missing result directory for {seq_name}")
        metrics = evaluate_sequence(seq_data_dir, seq_result_dir)
        results[seq_name] = metrics
        print(
            f"{seq_name}: PSNR={metrics['psnr']:.4f} "
            f"SSIM={metrics['ssim']:.4f} LPIPS={metrics['lpips']:.4f} "
            f"frames={metrics['num_frames']}"
        )

    summary = {
        key: float(np.mean([result[key] for result in results.values()]))
        for key in ("psnr", "ssim", "lpips")
    }
    results["mean"] = summary
    print(
        f"mean: PSNR={summary['psnr']:.4f} "
        f"SSIM={summary['ssim']:.4f} LPIPS={summary['lpips']:.4f}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
