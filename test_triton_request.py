#!/usr/bin/env python3
import json
import requests
import numpy as np
import base64
import wave
import io

def create_inference_request(audio_prompt_list, text_list):
    """
    创建 Triton 推理请求
    
    Args:
        audio_prompt_list: 音频提示文件路径列表（字符串列表）
        text_list: 要合成的文本列表
    """
    
    # 创建请求数据
    request_data = {
        "id": "test_request_1",
        "inputs": [
            {
                "name": "audio_prompt_list",
                "shape": [len(audio_prompt_list), 1],
                "datatype": "BYTES",
                "data": audio_prompt_list  # 直接是字符串列表
            },
            {
                "name": "text_list", 
                "shape": [len(text_list), 1],
                "datatype": "BYTES",
                "data": text_list
            }
        ],
        "outputs": [
            {
                "name": "audio_output"
            }
        ]
    }
    
    return request_data

def send_request(request_data, server_url="http://localhost:8000"):
    """
    发送推理请求到 Triton 服务器
    """
    url = f"{server_url}/v2/models/indextts/infer"
    headers = {"Content-Type": "application/json"}
    
    try:
        response = requests.post(url, json=request_data, headers=headers)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"请求失败: {e}")
        return None

def save_audio_output(response_data, output_path="output.wav"):
    """
    保存音频输出
    """
    if response_data and "outputs" in response_data:
        audio_output = response_data["outputs"][0]
        audio_data = audio_output["data"]
        
        # 解码音频数据
        audio_bytes = base64.b64decode(audio_data[0])
        
        # 将字节数据转换为 numpy 数组
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
        
        # 保存为 WAV 文件
        with wave.open(output_path, 'wb') as wav_file:
            wav_file.setnchannels(1)  # 单声道
            wav_file.setsampwidth(2)  # 16位
            wav_file.setframerate(22050)  # 采样率
            wav_file.writeframes(audio_array.tobytes())
        
        print(f"音频已保存到: {output_path}")
    else:
        print("没有收到有效的音频输出")

def main():
    # 示例用法
    print("=== IndexTTS Triton 推理测试 ===")
    
    # 检查服务器状态
    try:
        health_response = requests.get("http://localhost:8000/v2/health/ready")
        if health_response.status_code == 200:
            print("✓ 服务器状态: 正常")
        else:
            print("✗ 服务器状态: 异常")
            return
    except Exception as e:
        print(f"✗ 无法连接到服务器: {e}")
        return
    
    # 音频提示文件路径列表（字符串列表）
    audio_prompt_list = ["test_data/Donald_Trump_cut6.wav"]  # 请替换为实际的音频文件路径
    
    # 要合成的文本
    text_list = ["你好，这是一个测试。", "Hello, this is a test."]
    
    print(f"音频提示文件列表: {audio_prompt_list}")
    print(f"要合成的文本: {text_list}")
    
    # 创建请求
    request_data = create_inference_request(audio_prompt_list, text_list)
    
    # 发送请求
    print("\n正在发送推理请求...")
    response = send_request(request_data)
    
    if response:
        print("✓ 推理请求成功")
        print(f"响应 ID: {response.get('id', 'N/A')}")
        
        # 保存音频输出
        save_audio_output(response, "triton_output.wav")
    else:
        print("✗ 推理请求失败")

if __name__ == "__main__":
    main()
