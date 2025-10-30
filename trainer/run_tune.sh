python trainer/finetune_script.py --language zh\
                                --epochs 100\
                                --batch_size 4\
                                --grad_accumulation_steps 64\
                                --save_checkpoint checkpoints\
                                --save_epochs 5\
                                --enable_logging