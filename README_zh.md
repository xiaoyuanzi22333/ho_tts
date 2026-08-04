# HOTTS

[English](README.md)

### 环境准备

```bash
conda create -n hotts python=3.10 -y
conda activate hotts
conda install -c conda-forge ffmpeg

pip install torch torchvision torchaudio
pip install -e .
pip install -U "ray[serve]"
```

### 模型下载

```bash
sh model_download.sh
```

### 推理

本地直接推理（无需部署 / 调用 API）。默认面向**粤语（yue）**。

```bash
# 粤语示例（默认）
python inference.py

# 自定义文本 / 音色
python inference.py \
    --text "各位朋友，喺講《三國演義》之前啊，我唸一首詞畀大家聽下吓。" \
    --voice wavs/Andy_Lau.wav \
    --output output_yue.wav
```

| 参数 | 默认值 | 说明 |
| ---- | ------ | ---- |
| `--text` | 粤语示例句 | 待合成文本 |
| `--voice` | `wavs/Andy_Lau.wav` | 参考音色 wav |
| `--output` | `output.wav` | 输出路径 |
| `--config` | `checkpoints/config_yue.yaml` | 模型配置 |
| `--gpt_ckpt` | `checkpoints/gpt_tuned_yue.pth` | GPT 权重 |
| `--model_dir` | `checkpoints` | checkpoint 目录 |
| `--lang` | `yue` | `yue` 走 `infer_yue`；`zh` / `en` 走 `infer` |

### 训练

训练流程（扩词表 `expand_vocab` → 扩 GPT `expand_gpt` → 训练）见：[trainer/README_zh.md](trainer/README_zh.md)  
英文版：[trainer/README.md](trainer/README.md)

### 启动服务

```bash
python Ray_server.py --num_replicas=5 \
    --total_num_gpus=1 \
    --max_batch_size=4 \
    --batch_wait_timeout_s=0.05 \
    --server_port=8888
```

或编辑后运行：

```bash
bash start_ray_serve.sh
```

#### 配置项

| args | 说明 | dtype | default |
| ---- | ---- | ----- | ------- |
| num_replicas | 单机推理 replica 数 | int | 2 |
| total_num_gpus | 单机使用的 GPU 总数 | int | 1 |
| max_batch_size | 每个 replica 的最大 batch size | int | 8 |
| batch_wait_timeout_s | 等待凑 batch 的秒数 | float | 0.05 |
| server_port | 服务端口 | int | 8888 |
| load-zh-normal | 是否启用中英普通推理服务 | bool | False |
| load-zh-stream | 是否启用中英流式推理服务 | bool | False |
| load-yue-normal | 是否启用粤语普通推理服务 | bool | False |
| load-yue-stream | 是否启用粤语流式推理服务 | bool | False |

### 服务访问

### BaseURL: [http://10.233.120.4:8888](http://10.233.120.4:8888)

集群内部访问地址。建议将后端服务放在集群上调用该模型接口，以减少多模型之间的网络延时。该端口已通过 Service 映射到 32201。如需代理转发出集群访问，请自行配置。

#### 连通性测试

```bash
curl http://10.233.120.4:8888/test_server
```

请按实际配置修改 host 与端口。

成功时返回：`{"message":"Connect to Server"}`。

#### 单句测试

```bash
python test/use_inference_api.py --server_port=8888 \
    --text="This is a test for TTS server" \
    --user_name="chatgpt_man"
```

- **server_port:** 服务端口
- **text:** 输入文本
- **user_name:** `wavs/` 下的说话人 / prompt 名称

#### 并发测试

```bash
python test/run_simultaneous_scripts.py --server_port=8888 \
    --server_addr="localhost"
```

#### 注册用户音色

##### API 说明

```
/test_server
Method: GET
```

测试服务是否可访问。

```
/register_user
Method: POST
Parameters:
    - "user_name": string
    - "audio_base64": base64

Successful Returns:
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

Successfully Returns:
    - StreamResponse: audio data
```

更多接口说明见：[API_REFERENCE.md](API_REFERENCE.md)
