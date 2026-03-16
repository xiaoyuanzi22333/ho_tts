# for i in {1..50}; do
#     echo "第 $i 次训练"
accelerate launch --config_file trainer/single_accelerate_config.yaml trainer/train_script_accelerate.py \
    --epochs 600 \
    --scheduler_step 250 \
    --scheduler_gamma 0.5 \
    --batch_size 8 \
    --grad_accumulation_steps 64 \
    --save_epochs 20 \
    --num_workers 4 \
    --prefetch_factor 4 \
    --cfg_path "checkpoints/config_hoho.yaml" \
    --dvae_path "checkpoints/dvae.pth" \
    --gpt_checkpoint "checkpoints/gpt_hoho.pth" \
    --save_checkpoint "outputs/checkpoints_hohov2_0308" \
    --log_dir "outputs/logs_hohov2_indextts_0308" \
    --enable_logging
# done