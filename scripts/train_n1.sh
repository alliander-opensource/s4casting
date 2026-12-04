#!/usr/bin/env bash
# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail

cd "$(dirname "$0")/.."
cache=out/forecast-weather
bundle=icon-eu-n1-training-2020-2024-v1
pairs="$cache/$bundle"
sha256=be2d2a68ed1a2358f919090c6465a25e8e2196e554b8bb8a8ae1f76149927ce2
mkdir -p "$cache"

# Jobs sharing a checkout prepare the inputs once.
exec 9>"$cache/prepare.lock"
flock 9
if [[ ! -d "$pairs" ]]; then
    (
        stage=$(mktemp -d "$cache/.download-XXXXXX")
        trap 'rm -r -- "$stage"' EXIT
        uv run python -c 'import boto3, sys; boto3.client("s3").download_file("rdai-tst-data", sys.argv[1], sys.argv[2])' \
            "weather/$bundle.tar" "$stage/bundle.tar"
        printf '%s  %s\n' "$sha256" "$stage/bundle.tar" | sha256sum --check
        mkdir "$stage/pairs"
        tar -xf "$stage/bundle.tar" -C "$stage/pairs" calibration.json icon_eu_nl_long12_{2020..2024}.npz
        mv "$stage/pairs" "$pairs"
    )
fi
if [[ ! -f "$cache/lianderpower-1.1.0-benchmarks.ready" || ! -s data/LianderPower/weather.parquet ||
      ! -s data/LianderPower/measurements.parquet || ! -s data/liander2024/liander2024_targets.yaml ||
      ! -d data/fev_datasets ]]; then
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
