#!/usr/bin/env bash
accelerate launch --config_file config/multi_gpu.yaml \
    src/train_tts.py \
    --config config/train_loop.yaml 
