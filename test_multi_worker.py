#!/usr/bin/env python3
"""
测试多Worker并行处理脚本
"""

import asyncio
import aiohttp
import time
import json
import os
from typing import List

# 测试配置
BASE_URL = "http://localhost:8000"
TEST_AUDIO_FILE = "test_audio.wav"  # 请确保此文件存在
TEST_TEXTS = [
    "这是第一个测试文本，用于验证多worker并行处理。",
    "这是第二个测试文本，测试worker之间的负载均衡。", 
    "这是第三个测试文本，验证并发请求的处理能力。",
    "这是第四个测试文本，测试系统的稳定性。",
    "这是第五个测试文本，验证长时间运行的效果。",
    "这是第六个测试文本，测试高并发场景。",
    "这是第七个测试文本，验证内存使用情况。",
    "这是第八个测试文本，测试CPU利用率。"
]

async def send_tts_request(session: aiohttp.ClientSession, text: str, request_id: int) -> dict:
    """发送单个TTS请求"""
    start_time = time.time()
    
    payload = {
        "text": text,
        "audio_prompt": TEST_AUDIO_FILE,
        "user_name": f"test_user_{request_id}"
    }
    
    try:
        async with session.post(f"{BASE_URL}/process", json=payload) as response:
            if response.status == 200:
                # 读取流式响应
                audio_chunks = []
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line and not line.startswith("error:"):
                        audio_chunks.append(line)
                
                end_time = time.time()
                duration = end_time - start_time
                
                return {
                    "request_id": request_id,
                    "status": "success",
                    "duration": duration,
                    "chunks_received": len(audio_chunks),
                    "text": text[:30] + "..." if len(text) > 30 else text
                }
            else:
                error_text = await response.text()
                return {
                    "request_id": request_id,
                    "status": "error",
                    "error": f"HTTP {response.status}: {error_text}",
                    "duration": time.time() - start_time
                }
    except Exception as e:
        return {
            "request_id": request_id,
            "status": "error",
            "error": str(e),
            "duration": time.time() - start_time
        }

async def test_concurrent_requests(num_requests: int = 8):
    """测试并发请求"""
    print(f"=== 开始测试 {num_requests} 个并发请求 ===")
    
    # 检查测试音频文件
    if not os.path.exists(TEST_AUDIO_FILE):
        print(f"错误: 测试音频文件 {TEST_AUDIO_FILE} 不存在")
        print("请创建一个测试音频文件或修改 TEST_AUDIO_FILE 变量")
        return
    
    # 创建HTTP会话
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # 创建任务列表
        tasks = []
        for i in range(num_requests):
            text = TEST_TEXTS[i % len(TEST_TEXTS)]
            task = send_tts_request(session, text, i + 1)
            tasks.append(task)
        
        # 记录开始时间
        overall_start = time.time()
        
        # 并发执行所有请求
        print(f"发送 {num_requests} 个并发请求...")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 记录结束时间
        overall_end = time.time()
        total_duration = overall_end - overall_start
        
        # 分析结果
        successful_requests = 0
        failed_requests = 0
        total_processing_time = 0
        
        print("\n=== 测试结果 ===")
        print(f"总耗时: {total_duration:.2f} 秒")
        print(f"平均每个请求耗时: {total_duration/num_requests:.2f} 秒")
        print()
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"请求 {i+1}: 异常 - {result}")
                failed_requests += 1
            elif result["status"] == "success":
                print(f"请求 {i+1}: 成功 - 耗时 {result['duration']:.2f}s, 收到 {result['chunks_received']} 个音频块")
                print(f"        文本: {result['text']}")
                successful_requests += 1
                total_processing_time += result['duration']
            else:
                print(f"请求 {i+1}: 失败 - {result['error']}")
                failed_requests += 1
        
        print(f"\n=== 统计信息 ===")
        print(f"成功请求: {successful_requests}")
        print(f"失败请求: {failed_requests}")
        print(f"成功率: {successful_requests/num_requests*100:.1f}%")
        
        if successful_requests > 0:
            print(f"平均处理时间: {total_processing_time/successful_requests:.2f} 秒")
            print(f"并行效率: {total_processing_time/successful_requests/total_duration:.2f}x")
            
            # 判断是否真正并行
            if total_processing_time/successful_requests/total_duration > 1.5:
                print("✅ 检测到真正的并行处理！")
            else:
                print("⚠️  可能是线性处理，检查worker配置")

async def test_sequential_vs_concurrent():
    """比较顺序处理和并发处理的性能"""
    print("\n=== 比较顺序处理 vs 并发处理 ===")
    
    if not os.path.exists(TEST_AUDIO_FILE):
        print(f"错误: 测试音频文件 {TEST_AUDIO_FILE} 不存在")
        return
    
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # 顺序处理测试
        print("测试顺序处理...")
        sequential_start = time.time()
        sequential_results = []
        
        for i in range(4):
            text = TEST_TEXTS[i]
            result = await send_tts_request(session, text, i + 1)
            sequential_results.append(result)
        
        sequential_end = time.time()
        sequential_duration = sequential_end - sequential_start
        
        # 并发处理测试
        print("测试并发处理...")
        concurrent_start = time.time()
        
        tasks = []
        for i in range(4):
            text = TEST_TEXTS[i]
            task = send_tts_request(session, text, i + 5)
            tasks.append(task)
        
        concurrent_results = await asyncio.gather(*tasks)
        concurrent_end = time.time()
        concurrent_duration = concurrent_end - concurrent_start
        
        print(f"\n=== 性能比较 ===")
        print(f"顺序处理总耗时: {sequential_duration:.2f} 秒")
        print(f"并发处理总耗时: {concurrent_duration:.2f} 秒")
        print(f"性能提升: {sequential_duration/concurrent_duration:.2f}x")
        
        if sequential_duration/concurrent_duration > 1.5:
            print("✅ 多worker并行处理正常工作！")
        else:
            print("⚠️  可能没有真正的并行处理，检查worker配置")

async def main():
    """主函数"""
    print("=== IndexTTS 多Worker测试脚本 ===")
    print("此脚本将测试多worker的并行处理能力")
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
        print("请确保服务正在运行: uvicorn concurrent_http_redis:app --host 0.0.0.0 --port 8000 --workers 2")
        return
    
    print("✅ 服务连接正常")
    
    # 运行测试
    await test_concurrent_requests(8)
    await test_sequential_vs_concurrent()

if __name__ == "__main__":
    asyncio.run(main())
