#!/usr/bin/env bash
# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail

cd "$(dirname "$0")/.."
cache=out/forecast-weather
pairs="$cache/icon-eu-n1-training-2020-2024-v1"
bash data/get_n1_data.sh

# Jobs sharing a checkout prepare the benchmark inputs once.
exec 9>"$cache/prepare.lock"
flock 9
if [[ ! -f "$cache/lianderpower-1.1.0-benchmarks.ready" || ! -s data/LianderPower/weather.parquet ||
      ! -s data/LianderPower/measurements.parquet || ! -s data/liander2024/liander2024_targets.yaml ||
      ! -e data/fev_datasets/ercot_1M ]]; then
    bash data/get_data.sh
    touch "$cache/lianderpower-1.1.0-benchmarks.ready"
fi
exec 9>&-

run=$(mktemp -d "$cache/run-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
generator="$run/forecast_weather.pt"
echo "Training outputs: $run"
if [[ -f .env ]]; then
    export UV_ENV_FILE="${UV_ENV_FILE:-.env}"
fi
wandb_mode=$(uv run python -c 'import os; print(os.getenv("WANDB_MODE") or ("online" if os.getenv("WANDB_API_KEY") else "disabled"))')
generator_logging=()
lpt_logging=()
if [[ $wandb_mode != disabled ]]; then
    project=transformer-scaling
    export WANDB_RUN_GROUP="${run##*/}"
    generator_logging=(--wandb-project "$project")
    lpt_logging=(--logging.wandb.project="$project" --logging.wandb.mode="$wandb_mode")
    echo "W&B $wandb_mode: $project / $WANDB_RUN_GROUP"
else
    echo "W&B disabled. Set WANDB_API_KEY in .env to log training."
fi
(
    if [[ ${N1_GENERATOR_CPU:-0} == 1 ]]; then
        export CUDA_VISIBLE_DEVICES=""
    fi
    uv run python scripts/train_forecast_weather.py "$pairs"/icon_eu_nl_long12_{2020..2024}.npz \
        --calibration "$pairs/calibration.json" --output "$generator" "${generator_logging[@]}"
)

WANDB_JOB_TYPE=lpt exec uv run python scripts/train.py configs/transformer.toml \
    --machine.device_kind=cuda --machine.ddp=false --io.load_checkpoint=null --training.iteration=1 \
    --training.forecast_weather.generator="$generator" --training.gradient_accumulation_steps=4 \
    --benchmarking.batch_size=16 --training.maximum_steps=4000000 --io.output="$run/lpt" "${lpt_logging[@]}"
