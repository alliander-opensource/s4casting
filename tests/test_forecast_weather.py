# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from s4casting.data.forecast_weather import FORECAST_CHANNELS, LEADS, SOURCES, ForecastWeather
from scripts.train_forecast_weather import LEARNING_RATE, NPZ_VARIABLES, WARMUP, load_pairs, main, train


def _pairs():
    """Create two small archived runs with daytime and nighttime leads.

    Returns:
        dict: Arrays in the ICON-EU pairs format.
    """
    rng = np.random.default_rng(42)
    shape = (2, 9, 72, 2)
    reference = rng.uniform(1, 5, shape).astype("float32")
    reference[:, 7] += 1000
    forecast = reference + rng.normal(0, 0.1, shape).astype("float32")
    toa = np.full((2, 72, 2), 500, "float32")
    toa[:, ::3] = 0
    return {
        "init": np.array(["2020-05-01T00", "2020-05-01T06"], dtype="datetime64[h]"),
        "variables": NPZ_VARIABLES,
        "leads": LEADS,
        "analysis": reference,
        "forecast": forecast,
        "toa": toa,
        "analysis_direct": reference[:, 1] * 0.3,
        "forecast_direct": forecast[:, 1] * 0.4,
    }


def _write_calibration(calibration: Path) -> None:
    fit = {"a": [1.0] * 6, "b": [0.05] * 6, "rho": [0.5] * 6}
    calibration.write_text(
        json.dumps({
            "calibration": {"toa_max": 1.0, "wind100_per_wind10": 1.5, "sources": dict.fromkeys(SOURCES, fit)}
        }),
        encoding="utf-8",
    )


def test_training_pairs_preserve_order_units_and_valid_runs(tmp_path):
    """The training target is the issued forecast minus its reference, in N1 variable order."""
    data = _pairs()
    data["analysis"][1, 0, 0, 0] = np.nan
    path = tmp_path / "pairs.npz"
    np.savez(path, **data)
    error, analysis, day, toa, glob = load_pairs(path)
    assert error.shape == analysis.shape == (2, 72, 10)
    assert day.shape == toa.shape == (2, 72)
    assert glob.shape == (2, 4)
    for cell in range(2):
        fc, ref = data["forecast"][0, :, 1, cell], data["analysis"][0, :, 1, cell]
        expected = fc - ref
        expected[1] /= 500
        expected[6] = np.sqrt(fc[6]) - np.sqrt(ref[6])
        np.testing.assert_allclose(error[cell, 1, :-1], expected, atol=1e-6)
        np.testing.assert_allclose(error[cell, 1, -1], (0.4 * fc[1] - 0.3 * ref[1]) / 500, atol=1e-6)
    assert not error[:, ::3, [1, 9]].any()
    data["variables"] = NPZ_VARIABLES[::-1]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="expected variables"):
        load_pairs(path)


def test_train_generator_then_apply_n1(tmp_path: Path, monkeypatch):
    """One generator update yields an LPT-ready frozen checkpoint and the expected 78-hour cutoff."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pairs, calibration, checkpoint = (tmp_path / f for f in ("pairs.npz", "calibration.json", "forecast_weather.pt"))
    data = _pairs()
    np.savez(pairs, **data)
    _write_calibration(calibration)
    train([pairs], calibration, checkpoint, steps=1, batch_size=2)
    names = [*FORECAST_CHANNELS, "terrestrial_radiation", "unixtime"]
    forecast = ForecastWeather(checkpoint, names, p=1, older_run_share=1)
    assert not forecast.model.training
    assert all(not parameter.requires_grad for parameter in forecast.model.parameters())
    assert forecast.mean[7].item() == np.float32(data["analysis"][:, 7].mean(dtype=np.float64))

    n, horizon = 720, 324
    start = n - horizon
    col = forecast.col
    x = torch.ones(n, len(names) + 1)
    x[:, -1] = torch.arange(n) * 900  # horizon starts at 03 UTC, 27h into the older run
    x[:, col["terrestrial_radiation"]] = 500
    x[:, col["shortwave_radiation"]] = 200
    x[:, col["direct_radiation"]] = x[:, col["diffuse_radiation"]] = 100
    x[:, col["temperature_2m"]] = 10
    x[:, col["relative_humidity_2m"]] = 70
    x[:, col["pressure_msl"]] = x[:, col["surface_pressure"]] = 1000
    before, mask = x.clone(), torch.ones_like(x)
    torch.manual_seed(42)
    assert forecast(x, mask, horizon, 15)
    assert torch.equal(x[:start], before[:start])
    assert torch.equal(x[:, [0, -1]], before[:, [0, -1]])
    assert not mask[start:, col["terrestrial_radiation"]].any()
    assert mask[start : start + 205, forecast.forecast_cols].all()
    assert not mask[start + 205 :, forecast.forecast_cols].any()
    assert not torch.equal(
        x[start : start + 205, col["temperature_2m"]], before[start : start + 205, col["temperature_2m"]]
    )
    assert torch.isfinite(x).all()
    assert (x[:, col["rain"]] <= x[:, col["precipitation"]]).all()
    assert (x[:, col["dew_point_2m"]] <= x[:, col["temperature_2m"]]).all()
    assert torch.allclose(
        x[:, col["shortwave_radiation"]], x[:, col["direct_radiation"]] + x[:, col["diffuse_radiation"]], atol=1e-4
    )
    for interval, n_predict in ((15, 0), (1440, horizon)):
        assert not forecast(x, mask, n_predict, interval)


def test_generator_wandb_tracking(tmp_path, monkeypatch):
    """W&B receives the actual update, excludes local files, and sees exceptions from training."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pairs, calibration = tmp_path / "pairs.npz", tmp_path / "calibration.json"
    np.savez(pairs, **_pairs())
    _write_calibration(calibration)
    args = [
        str(pairs),
        "--calibration",
        str(calibration),
        "--output",
        str(tmp_path / "generator.pt"),
        "--steps",
        "1",
        "--batch-size",
        "2",
    ]

    with patch("scripts.train_forecast_weather.wandb.init") as init:
        tracked = [*args, "--wandb-project", "energy"]
        main(tracked)
        init.assert_called_once_with(project="energy", job_type="generator")
        context = init.return_value
        run = context.__enter__.return_value
        settings = run.config.update.call_args.args[0]
        assert settings["batch_size"] == 2
        assert settings["n_lead"] == 72
        assert str(tmp_path) not in str(settings)
        run.log.assert_called_once()
        (metrics,) = run.log.call_args.args
        assert np.isfinite(metrics["generator/loss"])
        assert metrics["generator/learning_rate"] == pytest.approx(LEARNING_RATE / WARMUP)
        assert run.log.call_args.kwargs == {"step": 1}
        context.__exit__.assert_called_once_with(None, None, None)

        calibration.unlink()
        with pytest.raises(FileNotFoundError):
            main(tracked)
        assert context.__exit__.call_args.args[0] is FileNotFoundError

        init.reset_mock()
        with pytest.raises(FileNotFoundError):
            main(args)
        init.assert_not_called()
