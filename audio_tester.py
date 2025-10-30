import time

import requests
import base64
import json
import logging
import wave

def fix_base64_padding(data: str) -> str:
    """如果 Base64 字符串缺少填充字符则进行修正。"""
    missing_padding = len(data) % 4
    if missing_padding:
        data += '=' * (4 - missing_padding)
    return data

# 设置日志记录
logging.basicConfig(level=logging.INFO)


def save_pcm_to_wav(pcm_byte_stream, output_wav_file, sample_rate, num_channels=1, sample_width=2):
    """
    将 PCM 字节流保存为 WAV 文件。

    参数：
        pcm_byte_stream (bytes): PCM 16-bit 字节流。
        output_wav_file (str): 保存的 WAV 文件路径。
        sample_rate (int): 音频采样率 (Hz)。
        num_channels (int): 音频通道数，默认值为 1（单通道）。
        sample_width (int): 每个样本的字节数，默认值为 2（16-bit PCM）。

    返回：
        None
    """
    try:
        with wave.open(output_wav_file, "wb") as wav_file:
            # 设置 WAV 文件参数
            wav_file.setnchannels(num_channels)      # 通道数
            wav_file.setsampwidth(sample_width)        # 每个样本的字节数
            wav_file.setframerate(sample_rate)         # 采样率
            # 写入 PCM 数据
            wav_file.writeframes(pcm_byte_stream)
        logging.info("WAV 文件已保存为: {output_wav_file}")
    except Exception as e:
        logging.info(f"保存 WAV 文件失败: {e}")


class TTSClient:
    def __init__(self, base_url, user_name, lang):
        """
        初始化 TTSClient 并进行预热。

        :param base_url: API 的基础 URL，例如 "http://localhost:8002"
        :param user_name: 用户名称，用于预热和推理
        :param lang: 语言代码，例如 "en" 或 "zh"
        """
        self.base_url = base_url
        self.user_name = user_name
        self.lang = lang

    def stream_inference(self, text):
        """
        流式推理方法，输入文本并逐块返回解码后的音频数据。

        :param text: 输入文本
        :yield: 推理后的音频数据块（已解码为字节数据）
        """
        url = f"{self.base_url}/stream_inference_yue"
        payload = {"text": text, "user_name": self.user_name, "lang": self.lang}
        headers = {"Content-Type": "application/json"}

        with requests.post(url, data=json.dumps(payload), headers=headers, stream=True) as response:
            if response.status_code != 200:
                raise Exception(f"Inference failed: {response.status_code}, {response.text}")

            for line in response.iter_lines(decode_unicode=True):
                if line.strip() == "END":
                    break

                try:
                    yield line # base64
                except Exception as e:
                    logging.info(f"Error decoding Base64 chunk: {e}")


# 示例使用
if __name__ == "__main__":
    # 配置基础 URL、用户名称和语言
    BASE_URL = "http://localhost:8888"
    USER_NAME = "linzhiling_new_1channel"
    LANG = "yue"

    # 初始化客户端
    tts_client = TTSClient(BASE_URL, USER_NAME, LANG)

    # 调用流式推理方法
    # input_text = "I'm an AI chatbot developed by Qu Tong company, nice to meet you!"
    input_text = "仲試咗啲新鮮嘅街頭小食，感覺真係好開心!"

    time0 = time.time()
    total_chunks = b""
    for chunk in tts_client.stream_inference(input_text):
        line_fixed = fix_base64_padding(chunk)
        decoded_chunk = base64.b64decode(line_fixed)
        total_chunks += decoded_chunk
        print(time.time() - time0)
        time0 = time.time()
        print(f"Received audio chunk of size: {len(chunk)} bytes")

    save_pcm_to_wav(total_chunks, "output.wav", 24000)
    logging.info("Received Audio saved to: %s", "output.wav")
