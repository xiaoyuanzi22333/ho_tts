#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
accelerate launch --config_file config/multi_gpu.yaml src/train_tts.py "$@"
