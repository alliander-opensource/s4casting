<!--
SPDX-FileCopyrightText: Contributors to the s4casting project

SPDX-License-Identifier: MPL-2.0
-->

# N1 ONBOARDING

A starting point for working on N1: training LPT with generated forecast weather. It explains the
idea, the background you need, and where everything is. For commands and file formats, see the N1
section of [USAGE](USAGE.md). For a hands-on tour, run
[notebook 06](../notebooks/06_forecast_weather_generator.ipynb) after reading this page.

## The problem

LPT (LianderPowerTransformer) forecasts the load on a grid asset from its past load and from weather.
Weather matters most inside the forecast window: tomorrow's solar feed-in depends on tomorrow's clouds.

In the training data, the weather inside the forecast window is a reanalysis: the best estimate, made
afterwards, of what actually happened. This page calls it the observed weather. In use, it is
a weather forecast, and a forecast is wrong in ways that grow the further ahead it looks. A model that
only ever trained on perfect weather learns to trust weather more than it should.

N1 lets LPT train on weather that looks like a forecast. A small model, the *generator*, learns what
forecast errors look like. During LPT training it replaces the observed weather in the forecast window
with a plausible forecast.

## How it works

```mermaid
flowchart LR
    A["ICON-EU archive:<br>forecast and reference pairs"] --> B["Stage 1:<br>train the generator"]
    B --> C["Frozen generator<br>(forecast_weather.pt)"]
    D["LianderPower:<br>load and observed weather"] --> E["Stage 2:<br>train LPT"]
    C --> E
    E --> F["LPT checkpoint"]
    F --> G["Benchmarks:<br>Liander2024, fev-bench"]
```

**Stage 1** trains the generator on archived runs of the ICON-EU weather model. For each run and grid
cell, the data pairs the forecast at leads 7 to 78 hours with a reference for the same hours, taken
from the first hours of later runs. The difference is the forecast error. The generator is a diffusion
model that learns to draw 72-hour error paths for ten weather variables at once, given the reference
weather, the time of day and the season. It has about 0.8 million parameters and trains in about an
hour on one GPU.

**Stage 2** trains LPT from scratch with the generator frozen. Each time the data loader draws a
training sample, it may pass the sample through the generator:

- Half of the eligible samples get a forecast (`p`). The others keep the observed weather.
- The forecast comes from the latest six-hourly run at or before the start of the forecast window or,
  two times out of three, from the run 24 hours older (`older_run_share`).
- The generated error is added to 16 weather channels inside the forecast window.
- Weather beyond lead 78 hours is hidden, as if the forecast had run out.
- Only samples at 10, 15, 30 or 60 minutes are eligible. Daily and weekly samples are left alone.

Stage 2 follows the schedule of the reference LPT at twice its length: 4 million steps, which takes
several weeks on one GPU. The benchmarks run every 10,000 steps along the way.

**The comparison** that matters is an N1-trained LPT against the reference LPT, trained on observed
weather only, on the same benchmark at the same step count.

## Background

You need four ideas. Each paragraph is the minimum; the links go deeper.

**Time series foundation models.** A foundation model is trained once on a large and varied collection
of series, so that it can forecast a series it has never seen without being retrained. LPT is trained on
the public LianderPower dataset, about 29 million parameters. It reads a *context* (the history, 21 to
512 days at rates from 10 minutes to one week) and forecasts a *horizon* at the end of it. Extra inputs
such as weather are *covariates*. LPT's output is probabilistic: a distribution for every time step, from
which quantiles are read. [Chronos](https://arxiv.org/abs/2403.07815) is a good first paper on the
idea, and [notebook 05](../notebooks/05_load_forecasting.ipynb) walks through this model.

**Transformers.** Both LPT and the generator are transformers. A transformer turns its input into a
sequence of *tokens* and lets every token look at the others through *attention*. In LPT a token is a
*patch* of eight consecutive time steps. In the generator a token is one forecast hour.
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) is the original paper.

**Diffusion models.** A diffusion model draws samples from a distribution instead of predicting one
value. In training, real examples are mixed with noise and the network learns to tell the two apart. To
draw a sample, start from pure noise and remove it step by step. Start from different noise and you get
a different, equally plausible sample. The generator uses a cosine noise schedule with velocity
prediction, and a 15-step sampler. Read [DDPM](https://arxiv.org/abs/2006.11239) for the idea, then
[velocity prediction](https://arxiv.org/abs/2202.00512) and
[DPM-Solver++](https://arxiv.org/abs/2211.01095) for these two choices.

**Weather forecasts.** A numerical weather model starts a new *run* several times a day. The *issue
time* is when a run starts, the *lead time* is how far ahead it predicts, and the *valid time* is the
hour predicted. A *reference* (also called analysis or reanalysis) is the best estimate of what actually
happened. ICON-EU is the European model of the German weather service, DWD. Radiation is often given as
a *clearness index*: the share of the sunlight at the top of the atmosphere that reaches the ground.

## Where things are

| Path | What it holds |
| --- | --- |
| [`src/s4casting/data/forecast_weather.py`](../src/s4casting/data/forecast_weather.py) | `Denoiser` (the generator network), `sample_error` (the sampler) and `ForecastWeather`, which applies a generator to one LPT sample |
| [`scripts/train_forecast_weather.py`](../scripts/train_forecast_weather.py) | Stage 1: `load_pairs` reads the pairs, `train` fits the generator |
| [`src/s4casting/core/tasks.py`](../src/s4casting/core/tasks.py) | `TaskDataset.__getitem__` calls the generator on each training sample |
| [`src/s4casting/core/batcher.py`](../src/s4casting/core/batcher.py) | Loads the generator when `training.forecast_weather` is configured |
| [`src/s4casting/core/config.py`](../src/s4casting/core/config.py) | `ForecastWeatherConfiguration`: `generator`, `p`, `older_run_share` |
| [`scripts/train.py`](../scripts/train.py), [`configs/transformer.toml`](../configs/transformer.toml) | Stage 2: the LPT training entry point and its configuration |
| [`scripts/train_n1.sh`](../scripts/train_n1.sh) | Runs both stages in one command |
| [`data/get_n1_data.sh`](../data/get_n1_data.sh), [`data/get_data.sh`](../data/get_data.sh) | Fetch the ICON-EU pairs, and LianderPower with the benchmarks |
| [`tests/test_forecast_weather.py`](../tests/test_forecast_weather.py) | Tests of both stages. Read them to see the behaviour the code promises. |

## Data

| Data | Where it comes from |
| --- | --- |
| LianderPower 1.1.0, Liander2024 and fev-bench | Public. `bash data/get_data.sh` downloads them. |
| ICON-EU forecast/reference pairs, 2020 to 2024 | Derived from the [DWD ICON-EU archive hosted by Open Climate Fix](https://huggingface.co/datasets/openclimatefix/dwd-icon-eu). The 3.6 GB bundle has no public download location yet: you get a link with your hand-over, and `data/get_n1_data.sh` fetches it. |
| Starter files for notebook 06 | A small sample of the pairs, a trained generator and an N1 LPT checkpoint. Also part of your hand-over. |

The generator can rescale its errors to resemble a particular forecast provider, through a
*calibration* stored with it. The provider fits rest on forecasts that are not open data. The open
copies of the bundle and of the generator therefore carry a neutral calibration and reproduce ICON-EU's
own error statistics. Results obtained with them will differ somewhat from results obtained with a
provider calibration.

## How results are judged

- **Liander2024** is the main benchmark: two-day forecasts at 15 minutes for Dutch grid assets in five
  groups (medium-voltage feeders, solar parks, station installations, transformers and wind parks). The
  headline metric is rCRPS: the CRPS, a score for probabilistic forecasts, divided by the range of the
  measured load, so that large and small assets count alike. Lower is better.
- **fev-bench** (energy tasks) checks that LPT still forecasts series from outside its training data.
- The **validation loss** on held-out LianderPower data shows whether training is healthy. It uses
  observed weather, so it cannot show whether N1 helps.

For the generator itself there is no benchmark yet. Notebook 06 shows two checks, the spread of the
error by lead time and how long an error lasts. Better checks are part of the work.

## Getting started

1. Install the project as in [INSTALLATION](INSTALLATION.md) and run `bash data/get_data.sh`.
2. Read [notebook 05](../notebooks/05_load_forecasting.ipynb) if LPT is new to you.
3. Put the starter files in `out/forecast-weather/starter/` and run
   [notebook 06](../notebooks/06_forecast_weather_generator.ipynb).
4. Run the tests: `uv run pytest tests/test_forecast_weather.py tests/test_tasks.py`.
5. Read the N1 section of [USAGE](USAGE.md), then the files in the table above, starting with
   `forecast_weather.py`.
6. Fetch the full bundle with `data/get_n1_data.sh` when you are ready to train a generator of your own.

Your hand-over note has the current state of the work, the open questions and your first tasks.
