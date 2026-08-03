import base64

import numpy as np
import requests
import soundfile as sf

url ="http://172.16.0.1:32201/stream_inference"
data = { "text": "你好，这是一个流式语音合成测试。", "lang": "ZH", "user_name": "chatgpt_man" }
response = requests.post(url, json=data, stream=True)
audio_chunks = [] 
for line in response.iter_lines():
    print("line", line)
    if line:
        decoded_line = line.decode('utf-8').strip()
        if decoded_line == "END":
            break
        audio_bytes = base64.b64decode(decoded_line)
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_chunks.append(audio_data)
full_audio = np.concatenate(audio_chunks)
sf.write("output_stream.wav", full_audio, 24000)
print("✅ 语音文件已保存为 output_stream.wav")
