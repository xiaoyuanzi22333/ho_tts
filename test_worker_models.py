#!/usr/bin/env python3
"""
测试每个Worker都有独立模型实例的脚本
"""

import asyncio
import aiohttp
import time
import json
import os
import subprocess
import psutil

# 测试配置
BASE_URL = "http://localhost:8000"
TEST_AUDIO_FILE = "test_audio.wav"  # 请确保此文件存在

async def check_worker_health():
    """检查所有worker的健康状态"""
    print("=== 检查Worker健康状态 ===")
    
    try:
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{BASE_URL}/health") as response:
                if response.status == 200:
                    health_data = await response.json()
                    print(f"Worker {health_data['worker_id']} - 状态: {health_data['status']}")
                    print(f"模型已初始化: {health_data.get('model_initialized', False)}")
                    return health_data
                else:
                    print(f"健康检查失败，状态码: {response.status}")
                    return None
    except Exception as e:
        print(f"健康检查异常: {e}")
        return None

async def send_test_request(session: aiohttp.ClientSession, text: str, request_id: int):
    """发送测试请求"""
    payload = {
        "text": text,
        "audio_prompt": TEST_AUDIO_FILE,
        "user_name": f"test_user_{request_id}"
    }
    
    try:
        async with session.post(f"{BASE_URL}/process", json=payload) as response:
            if response.status == 200:
                # 读取响应头，获取worker信息
                worker_info = response.headers.get('x-worker-id', 'unknown')
                print(f"请求 {request_id} 由 Worker {worker_info} 处理")
                
                # 读取流式响应
                audio_chunks = []
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line and not line.startswith("error:"):
                        audio_chunks.append(line)
                
                return {
                    "request_id": request_id,
                    "status": "success",
                    "worker_id": worker_info,
                    "chunks_received": len(audio_chunks)
                }
            else:
                error_text = await response.text()
                return {
                    "request_id": request_id,
                    "status": "error",
                    "error": f"HTTP {response.status}: {error_text}"
                }
    except Exception as e:
        return {
            "request_id": request_id,
            "status": "error",
            "error": str(e)
        }

def get_uvicorn_processes():
    """获取所有uvicorn进程"""
    processes = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if proc.info['name'] == 'python' and any('uvicorn' in cmd for cmd in proc.info['cmdline'] if cmd):
                processes.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return processes

def check_gpu_memory():
    """检查GPU内存使用情况"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("=== GPU内存使用情况 ===")
            for line in result.stdout.strip().split('\n'):
                if line:
                    parts = line.split(', ')
                    if len(parts) >= 4:
                        gpu_id, name, used, total = parts
                        print(f"GPU {gpu_id}: {name} - 已用: {used}MB / 总计: {total}MB")
        else:
            print("无法获取GPU信息")
    except Exception as e:
        print(f"检查GPU内存失败: {e}")

async def test_worker_distribution():
    """测试请求在worker间的分布"""
    print("\n=== 测试Worker分布 ===")
    
    if not os.path.exists(TEST_AUDIO_FILE):
        print(f"错误: 测试音频文件 {TEST_AUDIO_FILE} 不存在")
        return
    
    # 创建多个并发请求
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = []
        for i in range(8):
            text = f"这是第{i+1}个测试请求，用于验证worker分布。"
            task = send_test_request(session, text, i + 1)
            tasks.append(task)
        
        print("发送8个并发请求...")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 分析结果
        worker_distribution = {}
        successful_requests = 0
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"请求 {i+1}: 异常 - {result}")
            elif result["status"] == "success":
                worker_id = result.get("worker_id", "unknown")
                worker_distribution[worker_id] = worker_distribution.get(worker_id, 0) + 1
                successful_requests += 1
                print(f"请求 {i+1}: 成功 - Worker {worker_id}, 收到 {result['chunks_received']} 个音频块")
            else:
                print(f"请求 {i+1}: 失败 - {result['error']}")
        
        print(f"\n=== Worker分布统计 ===")
        print(f"成功请求: {successful_requests}")
        for worker_id, count in worker_distribution.items():
            print(f"Worker {worker_id}: 处理了 {count} 个请求")
        
        # 判断是否真正并行
        if len(worker_distribution) > 1:
            print("✅ 检测到多个Worker在处理请求！")
        else:
            print("⚠️  所有请求可能都在同一个Worker上处理")

async def test_model_independence():
    """测试模型独立性"""
    print("\n=== 测试模型独立性 ===")
    
    # 多次健康检查，看是否每次都返回相同的worker_id
    worker_ids = set()
    
    for i in range(5):
        health_data = await check_worker_health()
        if health_data:
            worker_ids.add(health_data['worker_id'])
        await asyncio.sleep(1)
    
    print(f"检测到的Worker ID: {worker_ids}")
    
    if len(worker_ids) > 1:
        print("✅ 检测到多个Worker进程！")
    else:
        print("⚠️  可能只有一个Worker在运行")

async def main():
    """主函数"""
    print("=== IndexTTS Worker模型独立性测试 ===")
    print("此脚本将验证每个worker都有独立的模型实例")
    print()
    
    # 检查服务是否运行
    try:
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{BASE_URL}/docs") as response:
                if response.status != 200:
                    print(f"错误: 服务未正常运行，状态码: {response.status}")
                    return
    except Exception as e:
        print(f"错误: 无法连接到服务 {BASE_URL}: {e}")
        print("请确保服务正在运行")
        return
    
    print("✅ 服务连接正常")
    
    # 检查uvicorn进程
    print("\n=== 检查Uvicorn进程 ===")
    uvicorn_processes = get_uvicorn_processes()
    print(f"检测到 {len(uvicorn_processes)} 个uvicorn进程:")
    for proc in uvicorn_processes:
        print(f"  PID: {proc.pid}, 命令行: {' '.join(proc.cmdline())}")
    
    # 检查GPU内存
    check_gpu_memory()
    
    # 测试模型独立性
    await test_model_independence()
    
    # 测试worker分布
    await test_worker_distribution()
    
    print("\n=== 测试完成 ===")
    print("如果看到多个Worker ID，说明多worker配置成功！")

if __name__ == "__main__":
    asyncio.run(main())
