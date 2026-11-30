#!/usr/bin/env bash
# HARA final settings on ImageNet-LT, Places-LT and CIFAR-100-LT (IR=100), run in sequence.
#   GPU=0 bash scripts/run_all.sh
set -euo pipefail

GPU=${GPU:-0}
SEED=${SEED:-42}
PYTHON=${PYTHON:-python}

for DS in imagenet places cifar; do
    "${PYTHON}" main.py --config "configs/hald_lora_${DS}.yaml" gpu "${GPU}" seed "${SEED}"
done
