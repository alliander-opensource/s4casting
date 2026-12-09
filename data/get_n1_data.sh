#!/usr/bin/env bash
# SPDX-FileCopyrightText: Contributors to the s4casting project
#
# SPDX-License-Identifier: MPL-2.0

# Fetch the N1 forecast/reference pairs into out/forecast-weather/.
# The bundle has no public download location yet. Point N1_BUNDLE_URL at your copy:
# an https:// link that downloads the file directly, s3://bucket/key, or a local path.
set -euo pipefail

cd "$(dirname "$0")/.."
cache=out/forecast-weather
pairs="$cache/icon-eu-n1-training-2020-2024-v1"
mkdir -p "$cache"

# Jobs sharing a checkout prepare the pairs once.
exec 9>"$cache/prepare.lock"
flock 9
if [[ -d "$pairs" ]]; then
    echo "N1 pairs already at $pairs"
    exit 0
fi
url="${N1_BUNDLE_URL:-}"
if [[ -z "$url" ]]; then
    echo "N1 pairs not found at $pairs." >&2
    echo "Set N1_BUNDLE_URL to the N1 training bundle: an https:// link, s3://bucket/key or a local .tar path." >&2
    exit 1
fi

stage=$(mktemp -d "$cache/.download-XXXXXX")
trap 'rm -r -- "$stage"' EXIT
bundle="$stage/bundle.tar"
case "$url" in
    s3://*)
        uv run python -c 'import boto3, sys
bucket, key = sys.argv[1].removeprefix("s3://").split("/", 1)
boto3.client("s3").download_file(bucket, key, sys.argv[2])' "$url" "$bundle"
        ;;
    http://* | https://*)
        curl -fL -o "$bundle" "$url"
        ;;
    *)
        bundle="$url"
        if [[ ! -f "$bundle" ]]; then
            echo "No file at $bundle" >&2
            exit 1
        fi
        ;;
esac
if ! tar -tf "$bundle" calibration.json > /dev/null 2>&1; then
    echo "$url is not the N1 training bundle (a tar archive with calibration.json)." >&2
    if [[ "$url" == http* ]]; then
        echo "A link to a sharing page downloads that page: use the link's direct-download form." >&2
    fi
    exit 1
fi
mkdir "$stage/pairs"
tar -xf "$bundle" -C "$stage/pairs" calibration.json icon_eu_nl_long12_{2020..2024}.npz
# The pairs are pinned; the calibration differs between copies of the bundle and is validated by the trainer.
(cd "$stage/pairs" && sha256sum --check --quiet) << 'EOF'
17a66a9ce09f1061f7cb85a4979f97256991d2ade99bdaafbfe8575e5b588966  icon_eu_nl_long12_2020.npz
22faf88c57186209e7c4d34a0e2bc98e6a3f928bb030b651412af5b3cf587d56  icon_eu_nl_long12_2021.npz
704b89be2a04b3e9d592265602ae944e0708d0369a673951d545d43fb45c58d0  icon_eu_nl_long12_2022.npz
817e9a272797e1f184d9e6d574a8c5b7bfe7338ceeae08f613db395300e292f9  icon_eu_nl_long12_2023.npz
2bf3fd9bdbb516b0a378623caee3e6d982fa23cde3aac8ae9cb89dba8e406a63  icon_eu_nl_long12_2024.npz
EOF
mv "$stage/pairs" "$pairs"
echo "N1 pairs ready at $pairs"
