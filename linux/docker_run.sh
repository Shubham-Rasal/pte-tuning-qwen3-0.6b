#!/usr/bin/env bash
# Host-side wrapper (macOS or Linux): build the image and run linux/run_linux.sh inside it.
# The model and the backing file are bind-mounted READ-ONLY into the container.
set -euo pipefail
cd "$(dirname "$0")/.."
docker build -t pte-linux:latest linux
docker run --rm -v "$PWD":/work -v "$PWD/backing":/work/backing:ro -v "$PWD/models":/work/models:ro \
  -w /work -e ADAPTER_A -e ADAPTER_B -e THREADS pte-linux:latest bash linux/run_linux.sh "$@"
