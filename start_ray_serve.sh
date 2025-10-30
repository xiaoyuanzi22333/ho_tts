python Ray_server.py --num_replicas=8 \
    --total_num_gpus=1 \
    --max_batch_size=4 \
    --batch_wait_timeout_s=0.03 \
    --server_port=8888 \
    --load-zh-stream \
    --load-yue-stream