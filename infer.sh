#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${PYTHON:-}" ]; then
    PY="$PYTHON"
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    PY="${CONDA_PREFIX}/bin/python"
else
    PY=""
    for candidate in \
        "${HOME}/miniconda3/envs/ho/bin/python" \
        "${HOME}/anaconda3/envs/ho/bin/python" \
        /mnt/data2_hdd/keke/envs/ho/bin/python
    do
        if [ -x "$candidate" ]; then
            PY="$candidate"
            break
        fi
    done
    if [ -z "$PY" ]; then
        PY="python"
    fi
fi

"$PY" src/infer.py --ckpt logs/ren8_transformer_100k/model.pth \
 --reference wav/Donald_Trump.wav \
 --text 明天的天气会如何呢 \
 --seed 114514
