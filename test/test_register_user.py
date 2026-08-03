import requests
import base64
import json
import os
import time
import threading
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

def test_register_user(user_name = "test_user_001"):
    """测试register_user接口"""
    
    # 服务器地址
    server_url = "http://localhost:8888/register_user"
    
    # 读取一个现有的音频文件作为测试数据
    test_audio_path = "wavs/chatgpt_man.wav"
    
    if not os.path.exists(test_audio_path):
        print(f"测试音频文件不存在: {test_audio_path}")
        print("请确保wavs文件夹中有音频文件用于测试")
        return
    
    try:
        # 读取音频文件并转换为base64
        with open(test_audio_path, 'rb') as f:
            audio_bytes = f.read()
            audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        # 准备请求数据
        request_data = {
            "user_name": user_name,
            "audio_base64": audio_base64
        }
        
        print(f"正在注册用户: {user_name}")
        print(f"音频文件大小: {len(audio_bytes)} bytes")
        
        # 发送POST请求
        response = requests.post(server_url, json=request_data)
        
        print(f"响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("注册成功!")
            print(f"响应数据: {json.dumps(result, indent=2)}")
            
            # 验证文件是否真的被保存了
            expected_file_path = f"wavs/{user_name}.wav"
            if os.path.exists(expected_file_path):
                file_size = os.path.getsize(expected_file_path)
                print(f"验证成功: 文件已保存到 {expected_file_path}")
                print(f"保存的文件大小: {file_size} bytes")
            else:
                print(f"警告: 文件未找到 {expected_file_path}")
        else:
            print(f"注册失败: {response.text}")
            
    except Exception as e:
        print(f"测试过程中出错: {str(e)}")

def test_register_user_without_audio():
    """测试没有音频数据的情况"""
    
    server_url = "http://localhost:8888/register_user"
    
    request_data = {
        "user_name": "test_user_002"
        # 故意不包含audio_base64
    }
    
    print("测试没有音频数据的情况...")
    
    try:
        response = requests.post(server_url, json=request_data)
        print(f"响应状态码: {response.status_code}")
        print(f"响应内容: {response.text}")
    except Exception as e:
        print(f"测试过程中出错: {str(e)}")

def test_register_user_without_name():
    """测试没有用户名的情况"""
    
    server_url = "http://localhost:8888/register_user"
    
    request_data = {
        "audio_base64": "dGVzdA=="  # 一些测试的base64数据
        # 故意不包含user_name
    }
    
    print("测试没有用户名的情况...")
    
    try:
        response = requests.post(server_url, json=request_data)
        print(f"响应状态码: {response.status_code}")
        print(f"响应内容: {response.text}")
    except Exception as e:
        print(f"测试过程中出错: {str(e)}")

def register_user_concurrent(user_name, server_url="http://localhost:8888/register_user"):
    """并发注册用户的函数"""
    try:
        # 读取测试音频文件
        test_audio_path = "wavs/chatgpt_man.wav"
        
        if not os.path.exists(test_audio_path):
            return {
                "user_name": user_name,
                "success": False,
                "error": f"测试音频文件不存在: {test_audio_path}"
            }
        
        # 读取音频文件并转换为base64
        with open(test_audio_path, 'rb') as f:
            audio_bytes = f.read()
            audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        # 准备请求数据
        request_data = {
            "user_name": user_name,
            "audio_base64": audio_base64
        }
        
        start_time = time.time()
        
        # 发送POST请求
        response = requests.post(server_url, json=request_data, timeout=30)
        
        end_time = time.time()
        response_time = end_time - start_time
        
        if response.status_code == 200:
            result = response.json()
            return {
                "user_name": user_name,
                "success": True,
                "response_time": response_time,
                "file_size": len(audio_bytes),
                "response": result
            }
        else:
            return {
                "user_name": user_name,
                "success": False,
                "response_time": response_time,
                "error": f"HTTP {response.status_code}: {response.text}"
            }
            
    except Exception as e:
        return {
            "user_name": user_name,
            "success": False,
            "error": str(e)
        }

def test_concurrent_registration(num_users=10, max_workers=5):
    """测试并发注册"""
    print(f"开始并发测试: {num_users} 个用户, {max_workers} 个并发线程")
    print("=" * 60)
    
    # 生成用户名称列表
    user_names = [f"concurrent_user_{i:03d}" for i in range(1, num_users + 1)]
    
    results = []
    start_time = time.time()
    
    # 使用线程池进行并发请求
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_user = {
            executor.submit(register_user_concurrent, user_name): user_name 
            for user_name in user_names
        }
        
        # 收集结果
        for future in as_completed(future_to_user):
            result = future.result()
            results.append(result)
            
            # 实时打印结果
            if result["success"]:
                print(f"✓ {result['user_name']}: 成功 ({result['response_time']:.3f}s)")
            else:
                print(f"✗ {result['user_name']}: 失败 - {result['error']}")
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # 统计结果
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    
    print("\n" + "=" * 60)
    print("测试结果统计:")
    print(f"总请求数: {len(results)}")
    print(f"成功: {len(successful)}")
    print(f"失败: {len(failed)}")
    print(f"成功率: {len(successful)/len(results)*100:.1f}%")
    print(f"总耗时: {total_time:.3f}秒")
    print(f"平均响应时间: {sum(r['response_time'] for r in successful)/len(successful) if successful else 0:.3f}秒")
    print(f"吞吐量: {len(successful)/total_time:.2f} 请求/秒")
    
    # 检查文件是否真的被保存了
    print("\n文件保存验证:")
    for result in successful:
        expected_file = f"wavs/{result['user_name']}.wav"
        if os.path.exists(expected_file):
            file_size = os.path.getsize(expected_file)
            print(f"✓ {result['user_name']}: 文件已保存 ({file_size} bytes)")
        else:
            print(f"✗ {result['user_name']}: 文件未找到")
    
    # 如果有失败的情况，显示详细信息
    if failed:
        print("\n失败详情:")
        for result in failed:
            print(f"- {result['user_name']}: {result['error']}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user_name", type=str, default="test_user_001", help="用户名")
    parser.add_argument("--test_concurrent", action="store_true", help="是否进行并发测试")
    parser.add_argument("--num_users", type=int, default=5, help="并发用户数量")
    parser.add_argument("--max_workers", type=int, default=3, help="最大并发线程数")
    
    args = parser.parse_args()
    
    print("开始测试register_user接口...")
    print("=" * 50)
    
    if args.test_concurrent:
        # 并发测试
        test_concurrent_registration(args.num_users, args.max_workers)
    else:
        # 单个测试
        test_register_user(args.user_name)
        print("\n" + "=" * 50)
        
        # 测试错误情况
        test_register_user_without_audio()
        print("\n" + "=" * 50)
        
        test_register_user_without_name()
        print("\n" + "=" * 50)
    
    print("测试完成!")
