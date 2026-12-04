# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0

"""Generate N1 forecast weather for the LPT training horizon using a frozen diffusion model."""

import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from numpy.core.multiarray import _reconstruct  # noqa: PLC2701 - NumPy reconstruction in the original checkpoint
from torch import nn

LEADS = range(7, 79)
RUN_INTERVAL_H, OLDER_RUN_H = 6, 24
DAY_TOA, KT_MAX, SOLAR_CONSTANT = 50.0, 1.2, 1361.0
RATES_MINUTES = (10, 15, 30, 60)
SAMPLING_STEPS = 15
SAMPLING_T_HIGH, SAMPLING_T_LOW = 0.996, 0.004
T2M, KT, RH, WIND, CLOUD, TD, PRECIP, PMSL, SNOW, KD = range(10)
VARIABLES = (
    "temperature",
    "clearness",
    "humidity",
    "wind",
    "cloud",
    "dew_point",
    "precipitation",
    "pressure",
    "snow_depth",
    "direct_clearness",
)
CALIBRATED = (T2M, KT, RH, WIND, CLOUD, KD)
SOURCES = ("weather2026", "stef50")
PRECIP_MIN, SNOW_MIN = 0.05, 0.001  # mm/h and m
FORECAST_CHANNELS = (
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "wind_speed_100m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "dew_point_2m",
    "precipitation",
    "rain",
    "snow_depth",
    "pressure_msl",
    "surface_pressure",
    "et0_fao_evapotranspiration",
    "vapour_pressure_deficit",
)


class Denoiser(nn.Module):
    """Small transformer over the leads; predicts the diffusion velocity of the error path."""

    def __init__(self, n_lead: int, n_var: int, width: int, layers: int, heads: int):
        """Build the network.

        Args:
            n_lead: Number of hourly leads in a path.
            n_var: Number of generated variables; the condition carries the same variables plus two.
            width: Embedding width.
            layers: Number of transformer layers.
            heads: Number of attention heads.
        """
        super().__init__()
        self.inp = nn.Linear(n_var + n_var + 2, width)
        self.pos = nn.Parameter(torch.zeros(n_lead, width))
        self.glob = nn.Sequential(nn.Linear(4 + 64, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.net = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(width, n_var)

    def forward(self, noisy: torch.Tensor, cond: torch.Tensor, glob: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the velocity.

        Args:
            noisy: Noised error path [B, lead, var].
            cond: Condition per lead [B, lead, var + 2]: analysis, daylight flag, top-of-atmosphere irradiance.
            glob: Condition per path [B, 4]: sine and cosine of issue hour and of day of year.
            t: Diffusion time in [0, 1], [B].

        Returns:
            torch.Tensor: Velocity [B, lead, var].
        """
        freq = torch.exp(torch.linspace(0, math.log(1000), 32, device=t.device))
        t_emb = torch.cat([torch.sin(t[:, None] * freq), torch.cos(t[:, None] * freq)], dim=1)
        h = self.inp(torch.cat([noisy, cond], dim=-1)) + self.pos + self.glob(torch.cat([glob, t_emb], dim=1))[:, None]
        return self.out(self.net(h))


@torch.no_grad()
def sample_error(model: Denoiser, cond: torch.Tensor, glob: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Draw standardised error paths with a second-order multistep sampler (DPM-Solver++ 2M).

    The model was trained with a cosine schedule and velocity prediction. Steps are evenly spaced in log
    signal-to-noise ratio; each uses the predicted clean path of this and the previous step. With 15 steps
    this kept the spread of the error that plain first-order sampling only reached with about 200.

    Args:
        model: Trained denoiser.
        cond: Condition per lead [B, lead, var + 2].
        glob: Condition per path [B, 4].
        n_steps: Number of sampling steps; the network is evaluated once more for the final clean path.

    Returns:
        torch.Tensor: Error paths [B, lead, var] in units of the training error standard deviation.
    """
    x = torch.randn(cond.shape[0], cond.shape[1], cond.shape[2] - 2, device=cond.device)
    log_snr = torch.linspace(_log_snr(SAMPLING_T_HIGH), _log_snr(SAMPLING_T_LOW), n_steps + 1, device=cond.device)
    times = torch.atan(torch.exp(-log_snr)) * 2 / math.pi
    alpha, sigma = torch.cos(times * math.pi / 2), torch.sin(times * math.pi / 2)
    previous, h_previous = None, None
    for i in range(n_steps):
        clean = alpha[i] * x - sigma[i] * model(x, cond, glob, times[i].expand(len(cond)))
        h = log_snr[i + 1] - log_snr[i]
        direction = clean if previous is None else (1 + h / (2 * h_previous)) * clean - h / (2 * h_previous) * previous
        x = sigma[i + 1] / sigma[i] * x - alpha[i + 1] * torch.expm1(-h) * direction
        previous, h_previous = clean, h
    return alpha[-1] * x - sigma[-1] * model(x, cond, glob, times[-1].expand(len(cond)))


def _log_snr(t: float) -> float:
    return math.log(math.cos(t * math.pi / 2) / math.sin(t * math.pi / 2))


def validate_calibration(calibration: dict) -> None:
    """Check the two source fits before training or sampling."""
    for name in ("toa_max", "wind100_per_wind10"):
        if not math.isfinite(calibration[name]) or calibration[name] <= 0:
            raise ValueError(f"Expected a positive finite calibration value for {name}")
    for source in SOURCES:
        for key in ("a", "b", "rho"):
            values = np.asarray(calibration["sources"][source][key])
            if values.shape != (len(CALIBRATED),) or not np.isfinite(values).all():
                raise ValueError(f"Expected six finite coefficients for {source}.{key}")
            if key == "rho" and (abs(values) > 1).any():
                raise ValueError(f"Expected correlations in [-1, 1] for {source}.{key}")


class ForecastWeather:
    """Add N1 errors in place before covariate dropout, masking weather after lead 78."""

    def __init__(
        self, checkpoint: str | Path, feature_names: list[str], p: float = 0.5, older_run_share: float = 0.6667
    ):
        """Load a frozen generator and map the weather and time channels after the load target."""
        # The original N1 checkpoint stores its five float32 scale vectors as NumPy arrays.
        safe_globals = getattr(torch.serialization, "safe_globals", nullcontext)
        with safe_globals([_reconstruct, np.ndarray, np.dtype, type(np.dtype("float32"))]):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        shape = saved.get("shape", {})
        if (shape.get("n_var"), shape.get("n_lead")) != (len(VARIABLES), len(LEADS)) or (
            tuple(saved.get("variables", ())) != VARIABLES or tuple(saved.get("leads", ())) != tuple(LEADS)
        ):
            raise ValueError("Expected an N1 weather generator with ten variables at hourly leads 7-78")
        self.model = Denoiser(**shape)
        self.model.load_state_dict(saved["model"])
        self.model.eval().requires_grad_(False)
        scales = {k: torch.as_tensor(v) for k, v in saved["scales"].items()}
        self.error_std, self.mean, self.std = scales["error_std"], scales["analysis_mean"], scales["analysis_std"]
        self.low = (scales["analysis_min"] - self.mean) / self.std
        self.high = (scales["analysis_max"] - self.mean) / self.std
        calibration = saved["calibration"]
        validate_calibration(calibration)
        self.toa_high = calibration["toa_max"]
        self.wind100_per_wind10 = calibration["wind100_per_wind10"]
        self.calibration = []
        for source in SOURCES:
            fit = {}
            for key, default in (("a", 1.0), ("b", 0.0), ("rho", 0.0)):
                coefficients = torch.full((len(VARIABLES),), default)
                coefficients[list(CALIBRATED)] = torch.as_tensor(
                    calibration["sources"][source][key], dtype=torch.float32
                )
                fit[key] = coefficients
            self.calibration.append(fit)
        self.p, self.older_run_share = p, older_run_share
        self.col = {name: 1 + feature_names.index(name) for name in (*FORECAST_CHANNELS, "terrestrial_radiation")}
        self.time = 1 + feature_names.index("unixtime")
        self.forecast_cols = [self.col[name] for name in FORECAST_CHANNELS]
        self.hidden_cols = [c for c in range(1, self.time) if c not in self.forecast_cols]

    def __call__(self, X: torch.Tensor, xm: torch.Tensor, n_predict: int, sample_interval_minutes: float) -> bool:
        """Put a generated forecast into the forecast window of one sample, in place.

        Args:
            X: Sample [T, F] in physical units: target, weather channels, time channels.
            xm: Input mask [T, F].
            n_predict: Forecast window at the end of the sample, in samples.
            sample_interval_minutes: Sample interval of this sample.

        Returns:
            bool: True when the sample was changed.
        """
        if n_predict <= 0 or sample_interval_minutes not in RATES_MINUTES or float(torch.rand(())) >= self.p:
            return False
        per_hour = 60 // int(sample_interval_minutes)
        per_day, step_s = 24 * per_hour, 3600 // per_hour
        n, start = X.shape[0], X.shape[0] - n_predict
        first = round(float(X[start, self.time]) / step_s) * step_s  # the time channel is float32: snap to the grid
        after_run = (first % (RUN_INTERVAL_H * 3600)) // step_s  # samples between the run and the first forecast sample
        if self.older_run_share and float(torch.rand(())) < self.older_run_share:
            after_run += OLDER_RUN_H * per_hour
        run = first - after_run * step_s

        # condition: the sample's own weather at the hourly leads;
        # a lead past the end of the sample takes the same hour of an earlier day
        rows = start - after_run + torch.arange(LEADS.start, LEADS.stop) * per_hour
        rows = rows - torch.div((rows - (n - 1)).clamp(min=0) + per_day - 1, per_day, rounding_mode="floor") * per_day
        if rows.min() < 0:
            return False
        toa, day, analysis = self._analysis(X[rows])
        if not (torch.isfinite(analysis).all() and torch.isfinite(toa).all()):
            return False
        cond = torch.cat(
            [
                ((analysis - self.mean) / self.std).clamp(self.low, self.high),
                day[:, None].float(),
                (toa[:, None].float() / SOLAR_CONSTANT).clamp(max=self.toa_high),
            ],
            dim=-1,
        )
        day_of_year = (run % (365.25 * 86400)) / 86400  # days since 1 January, to within a day
        angle_h, angle_d = 2 * math.pi * (run % 86400) / 86400, 2 * math.pi * day_of_year / 365.25
        glob = torch.tensor([math.sin(angle_h), math.cos(angle_h), math.sin(angle_d), math.cos(angle_d)])

        error = sample_error(self.model, cond[None], glob[None], SAMPLING_STEPS)[0] * self.error_std  # [lead, var]
        source = self.calibration[int(torch.randint(len(self.calibration), ()))]
        noise = torch.randn_like(error)
        for i in range(1, len(noise)):  # consecutive hours correlated by rho, variance stays 1
            noise[i] = source["rho"] * noise[i - 1] + torch.sqrt(1 - source["rho"] ** 2) * noise[i]
        error = source["a"] * error + source["b"] * noise
        error[:, [KT, KD]] *= day[:, None]

        # every forecast sample: hours after the run, and the error there (zero at 6 h, linear between hourly leads)
        lead_h = (after_run + torch.arange(n_predict)) / per_hour
        covered = (lead_h > LEADS.start - 1) & (lead_h <= LEADS.stop - 1)
        grid = torch.cat([torch.zeros(1, error.shape[1]), error])
        position = lead_h[covered] - (LEADS.start - 1)
        low = position.floor().long().clamp(max=len(grid) - 2)
        weight = (position - low)[:, None]
        e = (grid[low] * (1 - weight) + grid[low + 1] * weight).to(X.dtype)
        at = start + torch.nonzero(covered).squeeze(-1)

        toa, day, kt, kd = self._radiation(X[at])
        col = self.col
        before = X[at].clone()
        X[at, col["temperature_2m"]] += e[:, T2M]
        X[at, col["relative_humidity_2m"]] = (X[at, col["relative_humidity_2m"]] + e[:, RH]).clamp(0, 100)
        X[at, col["cloud_cover"]] = (X[at, col["cloud_cover"]] + e[:, CLOUD]).clamp(0, 100)
        X[at, col["wind_speed_100m"]] = (X[at, col["wind_speed_100m"]] + 3.6 * e[:, WIND]).clamp(min=0)  # km/h
        kt_new = (kt + e[:, KT]).clamp(0, KT_MAX)
        kd_new = torch.minimum((kd + e[:, KD]).clamp(min=0), kt_new)
        # irradiance on a plane facing the sun, above the atmosphere: direct normal = direct clearness times this
        normal = SOLAR_CONSTANT * (1 + 0.033 * math.cos(angle_d))
        radiation = {
            "shortwave_radiation": kt_new * toa,
            "direct_radiation": kd_new * toa,
            "diffuse_radiation": (kt_new - kd_new) * toa,
            "direct_normal_irradiance": (X[at, col["direct_normal_irradiance"]] + (kd_new - kd) * normal).clamp(min=0),
        }
        for name, value in radiation.items():
            X[at, col[name]] = torch.where(day, value, X[at, col[name]])
        self._apply_derived_weather(X, at, before, e)

        late = start + torch.nonzero(lead_h > LEADS.stop - 1).squeeze(-1)
        xm[late[:, None], self.forecast_cols] = 0
        xm[start:, self.hidden_cols] = 0
        return True

    def _analysis(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The weather rows the generator is conditioned on, in its variables.

        Args:
            w: Rows of a sample [rows, F].

        Returns:
            tuple: (top-of-atmosphere irradiance, daylight, weather [rows, var]).
        """
        toa, day, kt, kd = self._radiation(w)
        col = self.col
        wind10 = w[:, col["wind_speed_100m"]] / 3.6 / self.wind100_per_wind10
        analysis = torch.stack(
            [
                w[:, col["temperature_2m"]],
                kt,
                w[:, col["relative_humidity_2m"]],
                wind10,
                w[:, col["cloud_cover"]],
                w[:, col["dew_point_2m"]],
                w[:, col["precipitation"]].clamp(min=0).sqrt(),
                w[:, col["pressure_msl"]],
                w[:, col["snow_depth"]],
                kd,
            ],
            dim=-1,
        )
        return toa, day, analysis.float()

    def _apply_derived_weather(self, X: torch.Tensor, at: torch.Tensor, before: torch.Tensor, e: torch.Tensor) -> None:
        """Apply pressure, moisture and derived weather changes in place.

        Args:
            X: Sample [T, F]; temperature, humidity, wind and radiation already carry their error.
            at: Rows of the sample that the forecast covers.
            before: Those rows as they were.
            e: Error per row [rows, var].
        """
        col = self.col
        X[at, col["dew_point_2m"]] = torch.minimum(X[at, col["dew_point_2m"]] + e[:, TD], X[at, col["temperature_2m"]])
        X[at, col["pressure_msl"]] += e[:, PMSL]
        X[at, col["surface_pressure"]] += e[:, PMSL]  # the two differ by a constant at a site
        precipitation = (before[:, col["precipitation"]].clamp(min=0).sqrt() + e[:, PRECIP]).clamp(min=0) ** 2
        precipitation = torch.where(precipitation < PRECIP_MIN, 0.0, precipitation).to(X.dtype)
        wet = before[:, col["precipitation"]] > 0
        liquid = torch.where(
            wet,
            before[:, col["rain"]] / before[:, col["precipitation"]].clamp(min=1e-6),
            (X[at, col["temperature_2m"]] > 1).to(X.dtype),
        )
        X[at, col["precipitation"]] = precipitation
        X[at, col["rain"]] = precipitation * liquid.clamp(0, 1)
        snow = (before[:, col["snow_depth"]] + e[:, SNOW]).clamp(min=0)
        X[at, col["snow_depth"]] = torch.where(snow < SNOW_MIN, 0.0, snow).to(X.dtype)
        # the two channels the archive lacks follow from the others: add the change the formula gives
        for name, formula in (
            ("vapour_pressure_deficit", self._deficit),
            ("et0_fao_evapotranspiration", self._evapotranspiration),
        ):
            X[at, col[name]] = (before[:, col[name]] + formula(X[at]) - formula(before)).clamp(min=0)

    def _deficit(self, w: torch.Tensor) -> torch.Tensor:
        """Vapour pressure deficit (kPa) of weather rows, from temperature and relative humidity.

        Args:
            w: Rows of a sample [rows, F].

        Returns:
            torch.Tensor: Deficit per row.
        """
        t = w[:, self.col["temperature_2m"]]
        return 0.6108 * torch.exp(17.27 * t / (t + 237.3)) * (1 - w[:, self.col["relative_humidity_2m"]] / 100)

    def _evapotranspiration(self, w: torch.Tensor) -> torch.Tensor:
        """FAO-56 hourly reference evapotranspiration (mm per hour) of weather rows, from the channels LPT has.

        Args:
            w: Rows of a sample [rows, F].

        Returns:
            torch.Tensor: Evapotranspiration per row.
        """
        t, toa = w[:, self.col["temperature_2m"]], w[:, self.col["terrestrial_radiation"]]
        saturation = 0.6108 * torch.exp(17.27 * t / (t + 237.3))
        vapour = saturation * w[:, self.col["relative_humidity_2m"]] / 100
        slope = 4098 * saturation / (t + 237.3) ** 2
        gamma = 0.000665 * w[:, self.col["surface_pressure"]] / 10
        wind2 = w[:, self.col["wind_speed_100m"]] / 3.6 * 4.87 / math.log(67.8 * 100 - 5.42)
        shortwave, day = w[:, self.col["shortwave_radiation"]] * 0.0036, toa > DAY_TOA  # MJ m-2 per hour
        clear = torch.where(day, (shortwave / (0.75 * toa * 0.0036).clamp(min=1e-6)).clamp(0.3, 1.0), 0.6)
        longwave = 2.043e-10 * (t + 273.16) ** 4 * (0.34 - 0.14 * vapour.clamp(min=0).sqrt()) * (1.35 * clear - 0.35)
        net = 0.77 * shortwave - longwave
        net = net - torch.where(day, 0.1, 0.5) * net  # soil heat flux
        advection = gamma * 37 / (t + 273.16) * wind2 * (saturation - vapour)
        return ((0.408 * slope * net + advection) / (slope + gamma * (1 + 0.34 * wind2))).clamp(min=0)

    def _radiation(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-of-atmosphere irradiance, daylight flag, clearness index and direct clearness index of weather rows.

        Args:
            w: Rows of a sample [rows, F].

        Returns:
            tuple: (irradiance, daylight, clearness, direct clearness); the last two are 0 outside daylight.
        """
        toa = w[:, self.col["terrestrial_radiation"]]
        day = toa > DAY_TOA
        kt = torch.where(day, (w[:, self.col["shortwave_radiation"]] / toa.clamp(min=1)).clamp(0, KT_MAX), 0.0)
        kd = torch.where(
            day, torch.minimum((w[:, self.col["direct_radiation"]] / toa.clamp(min=1)).clamp(min=0), kt), 0.0
        )
        return toa, day, kt, kd
