<!--
SPDX-FileCopyrightText: Contributors to the s4casting project

SPDX-License-Identifier: MPL-2.0
-->

# USAGE

After installation, you're ready to run the code.

## Configuration Files

- Default configurations are provided in `.toml` format.
    - **`cpu.toml`** – for running on CPU only  
    - **`cuda.toml`** – for single-GPU CUDA execution  
    - **`cuda-ddp.toml`** – for multi-GPU distributed training using DDP (Distributed Data Parallel)  
    - **`cuda_medium_term.toml`** – for experiments for 1 year into the future.   
    - **`inference.toml`** – for running inference pipelines  
    - **`mps.toml`** – for Apple Silicon (M1/M2) using Metal Performance Shaders (MPS)  
    - **`transformer.toml`** – for transformer-specific model configurations
- Files placed in `configs/local/` are **ignored by Git**, making it a safe place for personal or machine-specific configs.

## Example usages

For **Distributed Data Parallel (DDP)** training, use `torchrun` to spawn multiple processes.  
For non-DDP usage, you can replace `torchrun` with `python`.

#### Inference
```bash
# Inference on cpu
uv run python3 scripts/inference.py --config-path configs/cuda-tiny.toml --data data/ameland.csv --target-col load --checkpoint data/checkpoint_tiny_99k.pt --show-plots
```

#### Training
```bash
# Train on CPU
uv run torchrun --standalone scripts/train.py configs/cpu.toml

# Train on CUDA (single GPU)
uv run torchrun --standalone scripts/train.py configs/cuda.toml

# Train on CUDA with DDP (multi-GPU)
uv run torchrun --standalone --nproc_per_node=4 scripts/train.py configs/cuda-ddp.toml

# overriding parameters on CLI
uv run torchrun --standalone scripts/train.py configs/cpu.toml --logging.wandb.project=main_project
uv run python scripts/train.py configs/cpu.toml --logging.mlflow.experiment=my_experiment

# overriding parameters via env variables
export S4_logging__wandb__project="main_project"
uv run torchrun --standalone scripts/train.py configs/cpu.toml
```

### Train LPT with generated forecast weather (N1)

New to N1? Start with the [N1 onboarding](N1_ONBOARDING.md) and
[notebook 06](../notebooks/06_forecast_weather_generator.ipynb).

N1 trains two models separately. A diffusion model learns weather forecast errors from archived ICON-EU runs.
LPT then trains from scratch on load. During this second stage, the data loader uses the frozen weather model
to turn reanalysis in the forecast window into a plausible issued forecast. The supplied
`checkpoint_500000.pt` is the reference LPT for performance comparisons.

On a Linux machine with `uv` and one allocated CUDA GPU, run both stages from the checkout with the
[N1 training script](../scripts/train_n1.sh). The training bundle has no public download location yet,
so point `N1_BUNDLE_URL` at your copy: an `https://` link that downloads the file directly, an
`s3://bucket/key` read with your AWS credentials, or a local path.

```bash
N1_BUNDLE_URL='https://example.org/icon-eu-n1-training-2020-2024-v1.tar' bash scripts/train_n1.sh
```

To fetch the bundle without starting training, run `bash data/get_n1_data.sh` with the same setting.

To log both stages to the W&B project `transformer-scaling`, put your key in the checkout’s
Git-ignored `.env` on each training server before running the script.

```dotenv
WANDB_API_KEY=your_wandb_api_key
```

The generator and LPT appear as separate runs in the same W&B group, named after the local run
directory. The generator logs loss and learning rate every 500 steps and at its final step.
LPT logs its training loss, validation and benchmark results, and uploads its checkpoints. Without
a key, the launcher uses local logging. To reuse an existing dotenv file, set `UV_ENV_FILE` to its path.

The first run fetches the 3.64 GB bundle, verifies the SHA-256 of the five training years, and caches
them with the calibration under `out/forecast-weather/icon-eu-n1-training-2020-2024-v1/`. Later runs reuse
that cache and need no `N1_BUNDLE_URL`. The forecast/reference pairs come from Dutch grid cells in the
[DWD ICON-EU archive hosted by Open Climate Fix](https://huggingface.co/datasets/openclimatefix/dwd-icon-eu).
The script downloads LianderPower and the benchmarks from their public hosts. Each invocation writes a fresh
generator and LPT checkpoints in a separate run directory, printed before training.
Set `N1_GENERATOR_CPU=1` to fit the generator on CPU. LPT still uses the GPU assigned by your scheduler,
with four microbatches of four samples per update and benchmark batches of 16.

**1. Fit the weather generator, or use an existing calibrated N1 generator.** Start with the prepared
hourly forecast/reference pairs, fetched by `bash data/get_n1_data.sh`. The original split used 2020–2024
for fitting and held out 2025 by issue date. A pair compares two forecasts for the same valid hour and
cell: the original forecast at lead 7–78 hours, and the 1–6 hour lead from a later run. A single training
example covers one run and cell.

| NPZ field | Contents |
| --- | --- |
| `init`, `leads`, `variables` | UTC issue timestamps, integer hours 7 through 78, and the variable names below in order |
| `forecast`, `analysis` | Arrays shaped `(runs, 9, 72, cells)`. The reference is stored under `analysis`. |
| `forecast_direct`, `analysis_direct`, `toa` | Hourly direct horizontal irradiance for the two forecasts and top-of-atmosphere irradiance, each shaped `(runs, 72, cells)` in W/m² |

The nine variables are `t2m` (°C), `sw` (W/m²), `rh` (%), `wind` (10 m wind speed in m/s),
`cloud` (%), `td` (°C), `precip` (mm in the hour), `pmsl` (hPa), and `snow` (depth in m).
Direct radiation supplies the tenth generated variable. Fit on data that includes daylight, precipitation
and snow so each variable has a measurable error distribution.

```bash
pairs=out/forecast-weather/icon-eu-n1-training-2020-2024-v1
uv run python scripts/train_forecast_weather.py "$pairs"/icon_eu_nl_long12_{2020..2024}.npz \
  --calibration "$pairs/calibration.json" --output out/forecast-weather/refit.pt
```

The calibration describes how weather2026 and STEF50 forecasts historically differed from ICON-EU.
For example, one provider's temperature errors may be smaller or change more between adjacent hours.
Each provider has a multiplier for the learned error (`a`), a scale for extra noise (`b`), and a
correlation between successive hours of that noise (`rho`). The trainer packages these values with the
weights for sampling. The target for training the diffusion model comes entirely from the prepared pairs.
The JSON has a top-level `calibration` object containing `wind100_per_wind10`, `toa_max`
(irradiance divided by 1361 W/m²), and `sources.{weather2026,stef50}.{a,b,rho}`. Each coefficient vector
follows temperature, total clearness, humidity, wind, cloud, and direct clearness, in that order.
The original fits used weather from before each benchmark's scoring period.
The provider fits rest on forecasts that are not open data, so the open copy of the bundle carries
neutral values for both providers (`a` = 1, `b` = 0, `rho` = 0). A generator packaged with it
reproduces ICON-EU's own error statistics.

The defaults are 40,000 updates with 2,048 paths per update. The five original training files need
roughly 20 GB of host RAM for preparation, plus model and minibatch memory. New fits accumulate
normalization statistics in float64. Existing calibrated generators use the statistics saved with their weights.

**2. Train a new LPT.** Use LianderPower 1.1.0, available through `bash data/get_data.sh`.
`configs/transformer.toml` has the model settings and the 17 weather channels in the same order as
`checkpoint-transformer.toml`. It reads those channels from the public Croissant release.
The example uses the generator from step 1. A generator fitted by the N1 training script is in that
run's directory, `out/forecast-weather/run-*/forecast_weather.pt`.

```bash
uv run python scripts/train.py configs/transformer.toml \
  --training.forecast_weather.generator=out/forecast-weather/refit.pt \
  --training.maximum_steps=4000000 --io.output=out/lpt-n1/
```

This follows the N1 recipe of doubling the original 2M-step schedule with half of eligible samples
augmented. LPT starts with a fresh optimizer and random weights. Its checkpoints contain LPT's model and
optimizer. At inference, supply the weather forecast available at the time of issue.

A CPU check on LianderPower location 0 illustrates the cutoff. The 21-day sample began on 2016-03-01,
and its 387-row forecast window began on March 17 at 23:15 UTC. Forcing the day-older run supplied 196
quarter-hours of forecast weather before covariate dropout. At the first forecast row, reanalysis temperature
was 2.44 °C and the generated forecast was 3.58 °C. All 755 scored positions were in the load channel,
including the masked context patches.

**3. Compare against the supplied LPT.** For the configured Liander2024 and fev benchmarks, the existing
training entry point can load a checkpoint and run its final benchmark hooks with zero training updates.
Use a separate output directory for the baseline. Compare it with the N1 run's step-500,000 benchmarks for
a matched step count, and report a final 4M-step result separately.

```bash
uv run python scripts/train.py configs/transformer.toml \
  --io.load_checkpoint=checkpoint_500000.pt --training.iteration=500000 \
  --training.maximum_steps=500000 --io.output=out/lpt-baseline-500k/
```

Both arms use the benchmark's own input weather, target locations, issue times and metrics. The
checkpoint's training TOML points to an earlier weather data source. Differences in that training data,
the learning-rate schedule and the terrestrial-radiation mask also matter when interpreting the comparison.

#### fev-bench
```bash
# Score a checkpoint on the configured fev-bench tasks (energy subset by default)
uv run python scripts/run_fevbench.py configs/transformer.toml --checkpoint out/checkpoint_10000.pt

# A quick look at two tasks with a single rolling window (no leaderboard)
uv run python scripts/run_fevbench.py configs/transformer.toml --checkpoint out/checkpoint_10000.pt --tasks epf_be ercot_1D --num-windows 1
```

#### Creating datasets in our format
The process of creating datasets in our format is handled by the `scripts/format_dataset.py` script. The process is fully described in `notebooks/00_data_preparation.ipynb`. The data used in the following examples are created by running a test once. Important to note is that all our data is measured for the UTC timezone.

```bash
uv run python3 scripts/format_dataset.py   --folder data/tests/sinusoid_data_raw  --output_dir data/example/output_test/   --target_col measurements   --time_col timestamp 

# To include location metadata (longitude and latitude), add the locations_file argument
uv run python3 scripts/format_dataset.py   --folder data/tests/sinusoid_data_raw --output_dir data/example/output_test/   --target_col measurements   --time_col timestamp --locations_file data/tests/sinusoid_locations/locations.csv
```

To incorporate weather data, it must first be downloaded manually from Open-Meteo using `scripts/download_weather_data.py`. Once downloaded, it can be referenced in your .toml configuration.

```bash
# example command to download weather data from open-meteo
uv run python3 scripts/download_weather_data.py --coords_csv data/tests/sinusoid_locations/locations.csv --start_date 2023-01-01 --end_date 2023-06-01 --output_dir data/example/weather_output
```

If you want more API calls than the default, put your Open-Meteo API key in a local .env file, see `.env.example` as reference.

## Track training with Weights & Biases (W&B)

Enable logging to W&B by adding this to your .toml:

```toml
[logging.wandb]
project = "forecasting-s4"
notes = "<SOME NOTES ABOUT THE RUN>"
mode = "online"
```

For online logging, export `WANDB_API_KEY` or put it in a local `.env` and start the trainer
with `uv run --env-file .env python scripts/train.py <config.toml>`.

Notes:
- W&B collects metrics, system stats, and artifacts so you can view runs on wandb.ai.
- Existing `[authentication].wandb_api_key` settings take precedence over `WANDB_API_KEY`.
- W&B online mode requires an API key. Set `mode = "offline"` when no key is available.
- A configured `run_id` resumes that run when it exists and creates it otherwise.

## Track training with MLflow

Configure MLflow with its own logging section:

```toml
[logging.mlflow]
uri = "http://127.0.0.1:5000/"
experiment = "dev"
```

The tracking `uri` is a free-form string that defaults to `http://127.0.0.1:5000/`:
any HTTP(S) endpoint or other URI accepted by `mlflow.set_tracking_uri` works
(e.g. a local server, a cluster service, or a managed tracking backend).

The workspace defaults to `default`. Other workspaces can be configured, but
MLflow Image Grid does not currently display their images.

If your tracking server stores artifacts in S3, AWS credentials with write
access to the artifact bucket are required (for example via environment
variables or the `[authentication]` section).

For local testing, start a SQL-backed workspace-enabled server:

```bash
uv run mlflow server --enable-workspaces
```

## Running in CodeEditor (VSCode on SageMaker)

> When using the CodeEditor application in SageMaker, always start your run inside a `screen` session. The terminal may freeze after a few hours of inactivity, and `screen` helps you resume your work safely.

### Screen Commands

- **Install screen** (required after each reboot):
  ```bash
  sudo apt-get install screen
  ```
- **Start a screen session**:
  ```bash
  screen
  ```
- **Detach from a session**:  
  Press `CTRL+A`, then `D`
- **Reconnect to a session**:
  ```bash
  screen -r
  ```
- **List active sessions**:
  ```bash
  screen -ls
  ```
