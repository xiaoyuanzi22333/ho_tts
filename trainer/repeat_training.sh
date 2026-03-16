#!/bin/bash

# 重复执行训练脚本50次
# 使用方法: bash trainer/repeat_training.sh

NUM_RUNS=50

echo "开始重复训练，总共执行 ${NUM_RUNS} 次"
echo "开始时间: $(date)"

for i in $(seq 1 ${NUM_RUNS}); do
    echo ""
    echo "=========================================="
    echo "第 ${i}/${NUM_RUNS} 次训练开始"
    echo "时间: $(date)"
    echo "=========================================="
    
    accelerate launch --config_file trainer/single_accelerate_config.yaml trainer/train_script_accelerate.py \
        --epochs 50 \
        --batch_size 8 \
        --grad_accumulation_steps 64 \
        --save_epochs 2 \
        --num_workers 2 \
        --prefetch_factor 2 \
        --cfg_path "checkpoints/config_hoho.yaml" \
        --dvae_path "checkpoints/dvae.pth" \
        --gpt_checkpoint "checkpoints/gpt_hoho.pth" \
        --save_checkpoint "outputs/checkpoints_hoho_0107" \
        --log_dir "outputs/logs_hoho_indextts_0107" \
        --enable_logging
    
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -ne 0 ]; then
        echo "❌ 第 ${i} 次训练失败，退出码: ${EXIT_CODE}"
        echo "是否继续执行剩余的训练？(y/n)"
        read -r response
        if [ "$response" != "y" ]; then
            echo "停止执行"
            exit $EXIT_CODE
        fi
    else
        echo "✅ 第 ${i} 次训练完成"
    fi
    
    echo "第 ${i} 次训练结束时间: $(date)"
done

echo ""
echo "=========================================="
echo "所有训练完成！"
echo "结束时间: $(date)"
echo "=========================================="

