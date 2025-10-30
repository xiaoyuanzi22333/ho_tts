torchrun --master_port 16666 \
    --master_addr 10.233.120.4 \
    --nnodes 2 \
    --node_rank 0 \
    --nproc_per_node 1 \
    trainer/train_script_ddp.py \
    --epochs 50 \
    --batch_size 4 \
    --grad_accumulation_steps 64 \
    --save_epochs 2 \
    --num_workers 8 \
    --prefetch_factor 8 \
    --cfg_path "checkpoints/config_yue.yaml" \
    --dvae_path "checkpoints/dvae.pth" \
    --gpt_checkpoint "checkpoints/gpt_yue.pth" \
    --save_checkpoint "checkpoints_yue_UNALdataset_nopretrain_811" \
    --log_dir "logs_yue_indextts_UNALdataset_nopretrain_811" \
    --enable_logging \
    --enable_ddp