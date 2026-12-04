# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0

"""Train the N1 weather-error generator on prepared hourly ICON-EU pairs."""

import argparse
import hashlib
import json
import logging
import math
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import wandb

from s4casting.data import forecast_weather
from s4casting.data.forecast_weather import (
    DAY_TOA,
    KD,
    KT,
    KT_MAX,
    LEADS,
    PRECIP,
    SOLAR_CONSTANT,
    VARIABLES,
    Denoiser,
    validate_calibration,
)

NPZ_VARIABLES = ("t2m", "sw", "rh", "wind", "cloud", "td", "precip", "pmsl", "snow")
MODEL_SHAPE = {"n_lead": len(LEADS), "n_var": len(VARIABLES), "width": 128, "layers": 4, "heads": 4}
SEED, LEARNING_RATE, WARMUP, EMA, GRAD_CLIP = 0, 3e-4, 1_000, 0.999, 1.0


def load_pairs(path: Path):
    """Read complete runs from an N1 archive.

    Returns:
        tuple: Forecast error, reference, daylight, normalized irradiance and issue time per (run, cell).
    """
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive["variables"]) != NPZ_VARIABLES or not np.array_equal(archive["leads"], LEADS):
            raise ValueError(f"{path}: expected variables {NPZ_VARIABLES} at hourly leads 7-78")
        init = pd.DatetimeIndex(archive["init"])
        reference, forecast = (np.asarray(archive[key], dtype=np.float32) for key in ("analysis", "forecast"))
        toa, ref_direct, fc_direct = (
            np.asarray(archive[key], dtype=np.float32) for key in ("toa", "analysis_direct", "forecast_direct")
        )

    if reference.ndim != 4 or reference.shape[:3] != (len(init), len(NPZ_VARIABLES), len(LEADS)):
        raise ValueError(f"{path}: expected (runs, 9 variables, 72 leads, cells), got {reference.shape}")
    cells = reference.shape[-1]
    if forecast.shape != reference.shape or any(
        x.shape != (len(init), len(LEADS), cells) for x in (toa, ref_direct, fc_direct)
    ):
        raise ValueError(f"{path}: forecast, reference and radiation arrays have inconsistent shapes")
    complete = ~init.isna()
    for array in (reference, forecast, toa, ref_direct, fc_direct):
        complete &= np.isfinite(array).all(axis=tuple(range(1, array.ndim)))
    init = init[complete]
    toa = toa[complete]
    day = toa > DAY_TOA

    def in_error_space(weather, direct):
        weather = weather[complete]
        if (weather[:, PRECIP] < 0).any():
            raise ValueError(f"{path}: precipitation must be nonnegative")
        weather[:, PRECIP] = np.sqrt(weather[:, PRECIP])
        weather[:, KT] = np.where(day, np.clip(weather[:, KT] / np.maximum(toa, 1), 0, KT_MAX), 0)
        kd = np.where(day, np.clip(direct[complete] / np.maximum(toa, 1), 0, weather[:, KT]), 0)
        weather = np.concatenate([weather, kd[:, None]], axis=1)
        return weather.transpose(0, 3, 2, 1).reshape(len(init) * cells, len(LEADS), len(VARIABLES))

    analysis = in_error_space(reference, ref_direct)
    error = in_error_space(forecast, fc_direct) - analysis
    hour = 2 * np.pi * init.hour.to_numpy() / 24
    year = 2 * np.pi * init.day_of_year.to_numpy() / 365.25
    glob = np.column_stack([np.sin(hour), np.cos(hour), np.sin(year), np.cos(year)])
    day = day.transpose(0, 2, 1).reshape(len(analysis), len(LEADS))
    toa = toa.transpose(0, 2, 1).reshape(len(analysis), len(LEADS)) / SOLAR_CONSTANT
    return error, analysis, day, toa, np.repeat(glob.astype("float32"), cells, axis=0)


def training_arrays(paths: list[Path]):
    """Fit the normalization on training pairs and keep the paths in CPU memory.

    Returns:
        tuple: Standardized errors, per-lead conditions, daylight, issue conditions and saved scales.
    """
    error, analysis, day, toa, glob = (
        np.concatenate(parts) for parts in zip(*(load_pairs(p) for p in paths), strict=True)
    )
    if not len(error) or not day.any():
        raise ValueError("Training pairs must contain complete runs and daylight hours")
    # Float64 accumulation avoids loss of precision when fitting on tens of millions of hourly rows.
    error_std = []
    means, stds = [], []
    for i in range(len(VARIABLES)):
        values = error[:, :, i]
        if i in (KT, KD):
            values = values[day]
        error_std.append(values.std(dtype=np.float64))
        means.append(analysis[:, :, i].mean(dtype=np.float64))
        stds.append(analysis[:, :, i].std(dtype=np.float64))
    scales = {
        "error_std": np.asarray(error_std, dtype=np.float32),
        "analysis_mean": np.asarray(means, dtype=np.float32),
        "analysis_std": np.asarray(stds, dtype=np.float32),
        "analysis_min": analysis.min(axis=(0, 1)),
        "analysis_max": analysis.max(axis=(0, 1)),
    }
    if any((scales[key] <= 0).any() or not np.isfinite(scales[key]).all() for key in ("error_std", "analysis_std")):
        raise ValueError(
            "Training pairs must have positive finite reference and error standard deviations in every variable"
        )
    error /= scales["error_std"]
    analysis -= scales["analysis_mean"]
    analysis /= scales["analysis_std"]
    cond = np.concatenate([analysis, day[..., None], toa[..., None]], axis=-1)
    return (
        torch.from_numpy(error),
        torch.from_numpy(cond),
        torch.from_numpy(day),
        torch.from_numpy(glob),
        {k: torch.from_numpy(v) for k, v in scales.items()},
    )


def train(
    paths: list[Path], calibration_file: Path, output: Path, steps: int, batch_size: int, run: wandb.Run | None = None
) -> None:
    """Fit an EMA denoiser and save the frozen-sampling checkpoint for LPT."""
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch size must be positive")
    calibration = json.loads(calibration_file.read_text(encoding="utf-8"))["calibration"]
    validate_calibration(calibration)
    error, cond, day, glob, scales = training_arrays(paths)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    model, ema = Denoiser(**MODEL_SHAPE).to(device), Denoiser(**MODEL_SHAPE).to(device)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * s / steps))
    )
    files = [*paths, calibration_file, Path(__file__), Path(forecast_weather.__file__)]
    hashes = {}
    for path in files:
        with path.open("rb") as source:
            hashes[str(path)] = hashlib.file_digest(source, "sha256").hexdigest()
    settings = {
        "seed": SEED,
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": LEARNING_RATE,
        "warmup": WARMUP,
        "ema": EMA,
        "gradient_clip": GRAD_CLIP,
        "device": device,
        "torch": str(torch.__version__),
        "precision": "bf16" if device == "cuda" else "fp32",
        "training_paths": len(error),
    }
    if run is not None:
        run.config.update({**MODEL_SHAPE, **settings})
    output.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        idx = torch.randint(len(error), (batch_size,), device=device).cpu()
        clean = error[idx].to(device)
        t = torch.rand(batch_size, device=device)
        alpha, sigma = torch.cos(t * math.pi / 2)[:, None, None], torch.sin(t * math.pi / 2)[:, None, None]
        noise = torch.randn_like(clean)
        target = alpha * noise - sigma * clean
        weight = torch.ones_like(target)
        weight[..., [KT, KD]] = day[idx].to(device=device, dtype=torch.float32)[..., None]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            prediction = model(alpha * clean + sigma * noise, cond[idx].to(device), glob[idx].to(device), t)
        loss = ((prediction.float() - target).square() * weight).sum() / weight.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for averaged, parameter in zip(ema.parameters(), model.parameters(), strict=True):
                averaged.lerp_(parameter, 1 - EMA)
        if step % 500 == 0 or step == steps:
            scalar_loss = loss.item()
            logging.info("step %d/%d loss %.4f", step, steps, scalar_loss)
            if run is not None:
                run.log({"generator/loss": scalar_loss, "generator/learning_rate": learning_rate}, step=step)
        if step % 10_000 == 0 or step == steps:
            saved = {
                "model": ema.state_dict(),
                "shape": MODEL_SHAPE,
                "scales": scales,
                "leads": list(LEADS),
                "variables": VARIABLES,
                "calibration": calibration,
                "step": step,
                "training": {**settings, "sha256": hashes},
            }
            with TemporaryDirectory(dir=output.parent) as tmp:
                staged = Path(tmp) / output.name
                torch.save(saved, staged)
                staged.replace(output)


def main(argv: list[str] | None = None) -> None:
    """Train a generator from the command line, optionally tracking it in W&B."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="+", help="Prepared N1 training NPZs, in chronological order")
    parser.add_argument("--calibration", type=Path, required=True, help="N1 source calibration report (JSON)")
    parser.add_argument("--output", type=Path, required=True, help="LPT-ready generator checkpoint (.pt)")
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--batch-size", type=int, default=2_048)
    parser.add_argument("--wandb-project", help="Track generator training in this Weights & Biases project")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tracking = wandb.init(project=args.wandb_project, job_type="generator") if args.wandb_project else nullcontext()
    with tracking as run:  # type: ignore[invalid-context-manager]  # SDK types omit None on successful exit
        train(args.pairs, args.calibration, args.output, args.steps, args.batch_size, run)


if __name__ == "__main__":
    main()
