#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
"${HO_PYTHON:-$HOME/miniconda3/envs/ho/bin/python}" -m accelerate.commands.launch --config_file config/single_gpu.yaml src/train_tts.py "$@"
