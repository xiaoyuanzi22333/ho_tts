#!/bin/bash
set -euo pipefail
export TZ=Asia/Hong_Kong
export CUDA_VISIBLE_DEVICES=1,2
cd "$(dirname "$0")"
if [ -n "${PYTHON:-}" ]; then
    PY="$PYTHON"
elif [ -x "${HOME}/miniconda3/envs/ho/bin/python" ]; then
    PY="${HOME}/miniconda3/envs/ho/bin/python"
elif [ -x /mnt/data2_hdd/keke/envs/ho/bin/python ]; then
    PY=/mnt/data2_hdd/keke/envs/ho/bin/python
else
    PY=python
fi
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
# 启动前确认两张指定显卡没有其他计算进程。
$PY - <<'PY'
import subprocess
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
for row in rows.splitlines():
    index,used,util=map(int,row.split(','))
    if index in (1,2) and (used>1000 or util>5):
        raise SystemExit(f'CUDA {index} busy: {used} MiB, {util}% utilization; training not started')
PY
mkdir -p logs/tts_hybrid_6gdn_6fa
PORT=$($PY -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
ARGS=()
if test -f logs/tts_hybrid_6gdn_6fa/checkpoint-last/model.pth; then
    ARGS=(--resume logs/tts_hybrid_6gdn_6fa/checkpoint-last/training_state)
fi
$PY -u -m accelerate.commands.launch --config_file config/two_gpu.yaml --main_process_port "$PORT" src/train_tts.py --config config/train_hybrid.yaml "${ARGS[@]}" 2>&1 | tee -a logs/tts_hybrid_6gdn_6fa/terminal.log
