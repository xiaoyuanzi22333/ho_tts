#!/bin/bash
set -euo pipefail
export TZ=Asia/Hong_Kong
export CUDA_VISIBLE_DEVICES=2,3
cd /mnt/data1/ho/tts
PY=/home/user/miniconda3/envs/ho/bin/python
mkdir -p logs/tts_cached_2gpu
$PY /mnt/data1/ho/.migration/check_gpus.py
PORT=$($PY -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
ARGS=()
if test -f logs/tts_cached_2gpu/checkpoint-last/model.pth; then
 ARGS=(--resume logs/tts_cached_2gpu/checkpoint-last/training_state)
fi
$PY -u -m accelerate.commands.launch --config_file config/two_gpu.yaml --main_process_port "$PORT" src/train_tts.py --config config/train_cached_2gpu.yaml "${ARGS[@]}" 2>&1 | tee -a logs/tts_cached_2gpu/terminal.log
