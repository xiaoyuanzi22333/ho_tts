# Index TTS Server API Reference

## 概述

Index TTS Server 是一个基于 Ray Serve 的文本转语音（TTS）服务，支持中文、英文和粤语的语音合成。服务提供了普通推理和流式推理两种模式。

## 服务配置

### 启动参数

| 参数 | 说明 | 类型 | 默认值 |
|------|------|------|--------|
| `--num_replicas` | 模型副本数量 | int | 2 |
| `--total_num_gpus` | GPU 总数 | int | 1 |
| `--max_batch_size` | 最大批处理大小 | int | 8 |
| `--batch_wait_timeout_s` | 批处理等待超时时间（秒） | float | 0.05 |
| `--server_port` | 服务端口 | int | 8888 |
| `--load-zh-normal` | 加载中文/英文普通模型 | bool | False |
| `--load-zh-stream` | 加载中文/英文流式模型 | bool | False |
| `--load-yue-normal` | 加载粤语普通模型 | bool | False |
| `--load-yue-stream` | 加载粤语流式模型 | bool | False |

### 启动示例

```bash
python Ray_server.py \
    --num_replicas=2 \
    --total_num_gpus=1 \
    --max_batch_size=8 \
    --batch_wait_timeout_s=0.05 \
    --server_port=8888 \
    --load-zh-normal \
    --load-zh-stream \
    --load-yue-normal \
    --load-yue-stream
```

---

## API 接口

### BASE URL
http://10.233.120.4:8888

<mark>
（集群内部访问地址，建议将后端服务放在集群上调用该模型接口，这样可以省去多模型之间的网络延时。该端口已通过 Service 服务映射到 32201。如果需要代理转发出集群访问，需要自行配置代理转发。）
</mark>


### 1. 健康检查

**端点**: `/test_server`  
**方法**: `GET`  
**描述**: 测试服务器是否正常运行

#### 请求示例

```bash
curl http://10.233.120.4:8888/test_server
```

#### 响应示例

```json
{
    "message": "Connect to Server"
}
```

---

### 2. 用户注册

**端点**: `/register_user`  
**方法**: `POST`  
**描述**: 注册用户并上传音色参考音频

#### 请求参数

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `user_name` | string | 是 | 用户名称（唯一标识） |
| `audio_base64` | string | 是 | Base64 编码的 WAV 音频文件 |

#### 请求示例

```bash
curl -X POST http://10.233.120.4:8888/register_user \
  -H "Content-Type: application/json" \
  -d '{
    "user_name": "john_doe",
    "audio_base64": "UklGRiQAAABXQVZFZm10IBAAA..."
  }'
```

#### 响应示例

**成功响应 (200)**:
```json
{
    "message": "User registered successfully",
    "user_name": "john_doe",
    "audio_file": "wavs/john_doe.wav",
    "file_size": 44100
}
```

**错误响应 (400)**:
```json
{
    "detail": "User name is required"
}
```

---

### 3. 普通 TTS 生成

**端点**: `/generate_tts`  
**方法**: `POST`  
**描述**: 生成完整的语音音频文件（非流式）

**注意**: 需要先通过 `--load-zh-normal` 或 `--load-yue-normal` 加载相应模型

#### 请求参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `text` | string | 是 | - | 要转换的文本 |
| `lang` | string | 是 | "EN" | 语言类型：EN/ZH/yue |
| `user_name` | string | 是 | "default_user" | 已注册的用户名 |

#### 请求示例

```bash
curl -X POST http://10.233.120.4:8888/generate_tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello, this is a test.",
    "lang": "EN",
    "user_name": "john_doe"
  }' \
  --output output.wav
```

```python
import requests

url = "http://10.233.120.4:8888/generate_tts"
data = {
    "text": "你好，这是一个测试。",
    "lang": "ZH",
    "user_name": "john_doe"
}

response = requests.post(url, json=data)
with open("output.wav", "wb") as f:
    f.write(response.content)
```

#### 响应

**成功响应 (200)**:
- Content-Type: `audio/wav`
- 返回 WAV 格式音频文件（采样率 24000 Hz）

**错误响应**:
- `400`: 缺少必填参数或用户名无效
- `500`: 服务器内部错误

---

### 4. 流式 TTS 生成（中文/英文）

**端点**: `/stream_inference`  
**方法**: `POST`  
**描述**: 流式生成语音音频（支持批处理）

**注意**: 需要先通过 `--load-zh-stream` 加载流式模型

#### 请求参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `text` | string | 是 | - | 要转换的文本 |
| `lang` | string | 是 | "EN" | 语言类型：EN/ZH |
| `user_name` | string | 是 | "default_user" | 已注册的用户名 |

#### 请求示例

```python
import requests
import base64
import numpy as np

url = "http://10.233.120.4:8888/stream_inference"
data = {
    "text": "This is a streaming test.",
    "lang": "EN",
    "user_name": "john_doe"
}

response = requests.post(url, json=data, stream=True)

audio_chunks = []
for line in response.iter_lines():
    if line:
        decoded_line = line.decode('utf-8').strip()
        if decoded_line == "END":
            break
        # 解码 Base64 音频数据
        audio_bytes = base64.b64decode(decoded_line)
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_chunks.append(audio_data)

# 合并所有音频块
full_audio = np.concatenate(audio_chunks)
```

#### 响应

**成功响应 (200)**:
- Content-Type: `text/plain`
- 流式返回 Base64 编码的音频数据块
- 每行一个 Base64 字符串
- 最后一行为 "END" 表示结束

**数据格式**:
```
<base64_audio_chunk_1>
<base64_audio_chunk_2>
...
<base64_audio_chunk_n>
END
```

---

### 5. 流式 TTS 生成（粤语）

**端点**: `/stream_inference_yue`  
**方法**: `POST`  
**描述**: 粤语流式生成语音音频（支持批处理）

**注意**: 需要先通过 `--load-yue-stream` 加载粤语流式模型

#### 请求参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `text` | string | 是 | - | 要转换的粤语文本 |
| `lang` | string | 是 | "yue" | 语言类型：yue |
| `user_name` | string | 是 | "default_user" | 已注册的用户名 |

#### 请求示例

```python
import requests
import base64
import numpy as np

url = "http://10.233.120.4:8888/stream_inference_yue"
data = {
    "text": "你好，呢個係測試。",
    "lang": "yue",
    "user_name": "john_doe"
}

response = requests.post(url, json=data, stream=True)

audio_chunks = []
for line in response.iter_lines():
    if line:
        decoded_line = line.decode('utf-8').strip()
        if decoded_line == "END":
            break
        audio_bytes = base64.b64decode(decoded_line)
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_chunks.append(audio_data)

full_audio = np.concatenate(audio_chunks)
```

#### 响应

与 `/stream_inference` 相同的响应格式。

---

## 错误代码

| 状态码 | 说明 |
|--------|------|
| 200 | 请求成功 |
| 400 | 请求参数错误（缺少必填参数、用户名无效等） |
| 500 | 服务器内部错误 |

### 常见错误信息

| 错误信息 | 原因 | 解决方法 |
|----------|------|----------|
| `Missing required parameters: text, lang` | 缺少必填参数 | 确保请求包含 text 和 lang 参数 |
| `please prompt a user name` | 使用了默认用户名 | 提供有效的用户名 |
| `please use a valid user name` | 用户名未注册 | 先调用 `/register_user` 注册用户 |
| `Internal server error` | 服务器内部错误 | 检查服务器日志 |

---

## 使用流程

### 1. 基本使用流程

```
1. 启动服务器（加载所需模型）
   ↓
2. 调用 /test_server 检查服务状态
   ↓
3. 调用 /register_user 注册用户音色
   ↓
4. 调用 /generate_tts 或 /stream_inference 生成语音
```

### 2. 完整示例

```python
import requests
import base64

# 1. 测试服务器
response = requests.get("http://10.233.120.4:8888/test_server")
print(response.json())  # {"message": "Connect to Server"}

# 2. 注册用户
with open("reference_audio.wav", "rb") as f:
    audio_data = f.read()
    audio_base64 = base64.b64encode(audio_data).decode('utf-8')

register_response = requests.post(
    "http://10.233.120.4:8888/register_user",
    json={
        "user_name": "my_voice",
        "audio_base64": audio_base64
    }
)
print(register_response.json())

# 3. 生成语音（普通模式）
tts_response = requests.post(
    "http://10.233.120.4:8888/generate_tts",
    json={
        "text": "Hello, this is my voice!",
        "lang": "EN",
        "user_name": "my_voice"
    }
)

with open("output.wav", "wb") as f:
    f.write(tts_response.content)

# 4. 生成语音（流式模式）
stream_response = requests.post(
    "http://10.233.120.4:8888/stream_inference",
    json={
        "text": "This is streaming audio.",
        "lang": "EN",
        "user_name": "my_voice"
    },
    stream=True
)

audio_chunks = []
for line in stream_response.iter_lines():
    if line:
        decoded = line.decode('utf-8').strip()
        if decoded == "END":
            break
        audio_bytes = base64.b64decode(decoded)
        audio_chunks.append(audio_bytes)
```

---

## 性能优化建议

### 1. 批处理优化
- 流式接口支持自动批处理
- 调整 `--max_batch_size` 和 `--batch_wait_timeout_s` 以平衡延迟和吞吐量

### 2. 副本配置
- 增加 `--num_replicas` 提高并发处理能力
- 根据 GPU 数量调整 `--total_num_gpus`

### 3. 模型选择
- 只加载需要的模型以节省内存
- 普通模式：适合生成完整音频
- 流式模式：适合实时交互场景

---

## 技术规格

- **音频格式**: WAV
- **采样率**: 24000 Hz
- **音频编码**: PCM 16-bit
- **支持语言**: 英文 (EN)、中文 (ZH)、粤语 (yue)
- **批处理**: 支持（流式接口）
- **并发**: 支持多副本部署

---

## 注意事项

1. **用户音色文件**: 
   - 建议使用 3-10 秒的清晰语音
   - 音频质量直接影响合成效果
   - 支持 WAV 格式

2. **模型加载**:
   - 服务启动时必须至少加载一个模型
   - 不同接口需要对应的模型支持

3. **资源管理**:
   - 每个模型副本会占用 GPU 显存
   - 合理配置副本数和 GPU 数量

4. **网络传输**:
   - 流式接口返回 Base64 编码数据
   - 普通接口直接返回二进制音频文件

---

## 故障排查

### 问题：服务无法启动
- 检查 GPU 是否可用
- 确认模型文件是否存在于 `checkpoints/` 目录
- 检查端口是否被占用

### 问题：生成音频失败
- 确认已加载对应的模型
- 检查用户名是否已注册
- 查看服务器日志获取详细错误信息

### 问题：音频质量差
- 提供更高质量的参考音频
- 确保文本内容与语言参数匹配
- 检查参考音频长度是否合适

---

## 联系与支持

如有问题，请查看服务器日志或联系技术支持团队。

