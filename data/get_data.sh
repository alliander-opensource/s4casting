#!/usr/bin/env bash
# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0

set -euo pipefail

URL="https://alldxpprdstor.blob.core.windows.net/large-content-media/LianderPower_v1.1.0%201.zip"
DEST="data/LianderPower"
ZIP="data/LianderPower_v1.1.0.zip"

mkdir -p "$DEST"

if [ -f "$ZIP" ] && unzip -t "$ZIP" &>/dev/null; then
    echo "$ZIP already exists and is valid, skipping download."
else
    echo "Downloading $ZIP..."
    curl -fL -o "$ZIP" "$URL"
fi

echo "Extracting data files..."
(
    extract=$(mktemp -d "$DEST/.extract-XXXXXX")
    trap 'rm -r -- "$extract"' EXIT
    unzip -jq "$ZIP" LianderPower/data/{croissant.json,measurements.parquet,weather.parquet} -d "$extract"
    mv "$extract"/{croissant.json,measurements.parquet,weather.parquet} "$DEST/"
)


echo "Downloading Liander2024 benchmark..."
# Liander2024 data 
uv run hf download OpenSTEF/liander2024-energy-forecasting-benchmark --repo-type dataset --local-dir data/liander2024

echo "Downloading the fev-bench energy datasets..."
# fev-bench energy tasks (the 26 Energy-domain tasks). The benchmark streams these from the
# Hugging Face Hub by default; this local mirror serves machines without Hub access when
# `datasets_prefix = "data/fev_datasets"` is set in the FevBenchBenchmark config section.
FEV_CONFIGS="proenfo_gfc12 proenfo_gfc14 proenfo_gfc17 entsoe_15T entsoe_30T entsoe_1H epf_be epf_de epf_fr epf_np epf_pjm \
  solar_with_weather_15T solar_with_weather_1H solar_1D solar_1W kdd_cup_2022_10T kdd_cup_2022_30T kdd_cup_2022_1D \
  ETT_15T ETT_1D ETT_1H ETT_1W ercot_1H ercot_1D ercot_1W ercot_1M"
# The Hub repo stores multi-frequency datasets as <dataset>/<freq>/ (e.g. entsoe/15T), while fev reads a
# mirror as <prefix>/<dataset_config>/ (e.g. entsoe_15T), so fetch both layouts and link the nested ones.
FEV_INCLUDES=""
for cfg in $FEV_CONFIGS; do FEV_INCLUDES="$FEV_INCLUDES --include $cfg/* --include ${cfg%_*}/${cfg##*_}/*"; done
uv run hf download autogluon/fev_datasets --repo-type dataset --local-dir data/fev_datasets $FEV_INCLUDES
for cfg in $FEV_CONFIGS; do
    nested="${cfg%_*}/${cfg##*_}"
    if [[ ! -e "data/fev_datasets/$cfg" && -d "data/fev_datasets/$nested" ]]; then
        ln -s "$nested" "data/fev_datasets/$cfg"
    fi
    compgen -G "data/fev_datasets/$cfg/*.parquet" > /dev/null || { echo "Missing fev dataset: $cfg" >&2; exit 1; }
done

echo "Done! Data available at $DEST"
