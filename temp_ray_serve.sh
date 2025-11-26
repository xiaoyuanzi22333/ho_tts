python Ray_server.py --num_replicas=5 \
    --total_num_gpus=1 \
    --max_batch_size=4 \
    --batch_wait_timeout_s=0.05 \
    --server_port=8888 \
    --load-ja-stream \
    --load-ja-normal \
    --server_port=8889