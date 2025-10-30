docker run --gpus '"device=0"' \
        -v /mnt/data2_hdd/yiming/index-tts/triton_server:/models \
        -v /mnt/data2_hdd/yiming/index-tts/test_data:/test_data \
        -v /mnt/data2_hdd/yiming/index-tts:/workspace \
        -p 8000:8000 -p 8011:8001 -p 8012:8002 \
        --name indextts_server \
        custom-tritonserver:24.07-py3 \
        tritonserver --model-repository=/models --log-verbose=3 --log-info=1 --log-error=1