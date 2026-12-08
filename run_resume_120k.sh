#!/bin/bash
set -euo pipefail
export TZ=Asia/Hong_Kong
export CUDA_VISIBLE_DEVICES=2,3
cd /mnt/data1/ho/tts
PY=/home/user/miniconda3/envs/ho/bin/python
$PY /mnt/data1/ho/.migration/check_gpus.py
mkdir -p logs/tts_resume_100k_120k
PORT=$($PY -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
$PY -u -m accelerate.commands.launch --config_file config/two_gpu.yaml --main_process_port "$PORT" src/train_tts.py --config config/train_resume_120k.yaml --resume logs/tts_cached_2gpu/checkpoint-last/training_state 2>&1 | tee -a logs/tts_resume_100k_120k/terminal.log
