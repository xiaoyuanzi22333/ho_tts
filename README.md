# HOTTS

[中文版](README_zh.md)

### Prepare environment

```bash
conda create -n hotts python=3.10 -y
conda activate hotts
conda install -c conda-forge ffmpeg
# if have promblem use below
conda install -c conda-forge "ffmpeg" "python=3.10*=*_cpython" --freeze-installed

pip install torch torchvision torchaudio
pip install -e .
pip install -U "ray[serve]"
```

### Model download

```bash
sh model_download.sh
```

### Inference

Local inference only (no server / API). Defaults to **Cantonese (yue)**.

```bash
# Cantonese example (default)
python inference.py

# Custom text / voice
python inference.py \
    --text "各位朋友，喺講《三國演義》之前啊，我唸一首詞畀大家聽下吓。" \
    --voice wavs/Andy_Lau.wav \
    --output output_yue.wav
```


| arg           | default                         | notes                                      |
| ------------- | ------------------------------- | ------------------------------------------ |
| `--text`      | Cantonese sample sentence       | text to synthesize                         |
| `--voice`     | `wavs/Andy_Lau.wav`             | reference prompt wav                       |
| `--output`    | `output.wav`                    | output path                                |
| `--config`    | `checkpoints/config_yue.yaml`   | model config                               |
| `--gpt_ckpt`  | `checkpoints/gpt_tuned_yue.pth` | GPT weights                                |
| `--model_dir` | `checkpoints`                   | checkpoint directory                       |
| `--lang`      | `yue`                           | `yue` → `infer_yue`; `zh` / `en` → `infer` |




### Training

Training workflow (`expand_vocab` → `expand_gpt` → train): see [trainer/README.md](trainer/README.md)  
Chinese version: [trainer/README_zh.md](trainer/README_zh.md)

### Start server

```bash
python Ray_server.py --num_replicas=5 \
    --total_num_gpus=1 \
    --max_batch_size=4 \
    --batch_wait_timeout_s=0.05 \
    --server_port=8888
```

Or edit and run:

```bash
bash start_ray_serve.sh
```



#### Configs


| args                 | usage                                       | dtype | default |
| -------------------- | ------------------------------------------- | ----- | ------- |
| num_replicas         | model replicas for inference on one server  | int   | 2       |
| total_num_gpus       | total number of GPUs to use on one server   | int   | 1       |
| max_batch_size       | max batch size for batching on each replica | int   | 8       |
| batch_wait_timeout_s | seconds to wait for batching                | float | 0.05    |
| server_port          | service port                                | int   | 8888    |
| load-zh-normal       | enable custom zh/en service                 | bool  | False   |
| load-zh-stream       | enable streaming zh/en service              | bool  | False   |
| load-yue-normal      | enable custom yue service                   | bool  | False   |
| load-yue-stream      | enable streaming yue service                | bool  | False   |




### Server access



### BaseURL: [http://10.233.120.4:8888](http://10.233.120.4:8888)

Cluster-internal address. Prefer calling this service from within the cluster to avoid cross-model network latency. The port is mapped via Service to 32201. Configure your own proxy if you need access from outside the cluster.

#### Quick test

```bash
curl http://10.233.120.4:8888/test_server
```

Change the host and port to match your setup.

A successful response looks like: `{"message":"Connect to Server"}`.

#### Single sentence test

```bash
python test/use_inference_api.py --server_port=8888 \
    --text="This is a test for TTS server" \
    --user_name="chatgpt_man"
```

- **server_port:** deployed service port
- **text:** input text
- **user_name:** registered speaker / prompt name under `wavs/`



#### Concurrent sentence test

```bash
python test/run_simultaneous_scripts.py --server_port=8888 \
    --server_addr="localhost"
```



#### Register user voice



##### API details

```
/test_server
Method: GET
```

Check whether the server is reachable.

```
/register_user
Method: POST
Parameters:
    - "user_name": string
    - "audio_base64": base64

Successful returns:
    - "message": "User registered successfully"
    - "user_name": string
    - "audio_file": string (saved audio file path)
    - "file_size": int (audio file size)
```

```
/stream_inference
Method: POST
Parameters:
    - "text": string
    - "lang": "EN"/"ZH"/"yue"
    - "user_name": string

Successful returns:
    - StreamResponse: audio data
```

More API docs: [API_REFERENCE.md](API_REFERENCE.md)

## Autoregressive TTS training and hybrid GDN backbone

The WenetSpeech4TTS training project is documented in [README_TTS.md](README_TTS.md) and [HYBRID_TRAINING.md](HYBRID_TRAINING.md). It supports the original attention backbone and a GDN/attention hybrid, speaker conditioning, and cached inference.
