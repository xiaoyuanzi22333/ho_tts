# for i in {1..50}; do
#     echo "第 $i 次训练"
accelerate launch --config_file trainer/single_accelerate_config.yaml trainer/train_script_accelerate.py \
    --epochs 600 \
    --scheduler_step 250 \
    --scheduler_gamma 0.5 \
    --batch_size 16 \
    --grad_accumulation_steps 32 \
    --save_epochs 2 \
    --num_workers 4 \
    --prefetch_factor 4 \
    --cfg_path "checkpoints/config_malay.yaml" \
    --dvae_path "checkpoints/dvae.pth" \
    --gpt_checkpoint "checkpoints/gpt_malay.pth" \
    --save_checkpoint "outputs/checkpoints_Malaya_0420" \
    --log_dir "outputs/logs_Malaya_indextts_0420" \
    --enable_logging
# done