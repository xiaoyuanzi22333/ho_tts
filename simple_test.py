#!/usr/bin/env python3
import requests
import base64
import json

def test_triton_connection():
    """测试 Triton 服务器连接"""
    try:
        # 测试健康检查
        health_response = requests.get("http://localhost:8000/v2/health/ready")
        print(f"健康检查状态码: {health_response.status_code}")
        
        # 获取模型信息
        model_response = requests.get("http://localhost:8000/v2/models/indextts")
        print(f"模型信息状态码: {model_response.status_code}")
        
        if model_response.status_code == 200:
            model_info = model_response.json()
            print("模型信息:")
            print(f"  名称: {model_info['name']}")
            print(f"  版本: {model_info['versions']}")
            print(f"  平台: {model_info['platform']}")
            print(f"  输入: {[inp['name'] for inp in model_info['inputs']]}")
            print(f"  输出: {[out['name'] for out in model_info['outputs']]}")
        
        return True
    except Exception as e:
        print(f"连接测试失败: {e}")
        return False

def create_simple_request():
    """创建一个简单的测试请求（需要音频文件）"""
    
    # 这里需要一个实际的音频文件
    audio_file = "sample_audio.wav"
    
    try:
        # 读取音频文件
        with open(audio_file, 'rb') as f:
            audio_data = f.read()
        
        # 编码为 base64
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        # 创建请求
        request_data = {
            "id": "simple_test",
            "inputs": [
                {
                    "name": "audio_prompt_list",
                    "shape": [1, 1],
                    "datatype": "BYTES",
                    "data": [audio_base64]
                },
                {
                    "name": "text_list",
                    "shape": [1, 1],
                    "datatype": "BYTES",
                    "data": ["测试文本"]
                }
            ],
            "outputs": [
                {
                    "name": "audio_output"
                }
            ]
        }
        
        print("请求数据已准备")
        return request_data
        
    except FileNotFoundError:
        print(f"音频文件不存在: {audio_file}")
        print("请提供一个音频提示文件")
        return None
    except Exception as e:
        print(f"创建请求失败: {e}")
        return None

def send_test_request(request_data):
    """发送测试请求"""
    try:
        response = requests.post(
            "http://localhost:8000/v2/models/indextts/infer",
            json=request_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"请求状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✓ 推理请求成功!")
            print(f"响应 ID: {result.get('id', 'N/A')}")
            print(f"模型名称: {result.get('model_name', 'N/A')}")
            print(f"模型版本: {result.get('model_version', 'N/A')}")
            
            if 'outputs' in result:
                output = result['outputs'][0]
                print(f"输出名称: {output['name']}")
                print(f"输出形状: {output['shape']}")
                print(f"输出类型: {output['datatype']}")
                print(f"输出数据长度: {len(output['data'])}")
            
            return result
        else:
            print(f"✗ 请求失败: {response.text}")
            return None
            
    except Exception as e:
        print(f"发送请求失败: {e}")
        return None

def main():
    print("=== IndexTTS Triton 简单测试 ===\n")
    
    # 1. 测试连接
    print("1. 测试服务器连接...")
    if not test_triton_connection():
        return
    print("✓ 连接测试通过\n")
    
    # 2. 创建请求
    print("2. 创建推理请求...")
    request_data = create_simple_request()
    if not request_data:
        print("请确保有音频文件，然后重新运行")
        return
    print("✓ 请求数据已准备\n")
    
    # 3. 发送请求
    print("3. 发送推理请求...")
    result = send_test_request(request_data)
    
    if result:
        print("\n✓ 测试完成!")
    else:
        print("\n✗ 测试失败!")

if __name__ == "__main__":
    main()
