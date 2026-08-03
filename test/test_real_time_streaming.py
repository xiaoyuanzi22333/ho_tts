#!/usr/bin/env python3
import asyncio
import aiohttp
import base64
import numpy as np
import wave
import time
import json
from typing import List

def save_audio_chunks(audio_chunks: List[str], output_filename: str, sample_rate: int = 24000):
    """Save base64 encoded audio chunks to WAV file"""
    full_audio = b''
    for chunk in audio_chunks:
        try:
            decoded_chunk = base64.b64decode(chunk)
            full_audio += decoded_chunk
        except Exception as e:
            print(f"Error decoding chunk: {e}")
            continue
    
    if not full_audio:
        print("No valid audio data to save")
        return
    
    audio_int16 = np.frombuffer(full_audio, dtype=np.int16)
    
    with wave.open(output_filename, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())
    
    print(f"Audio saved to {output_filename} ({len(audio_int16)} samples)")

async def test_real_time_streaming():
    """Test real-time streaming with timestamps"""
    print("Testing real-time TTS streaming...")
    
    # Test data
    audio_prompts = [
        "test/test_data/Andy_Lau_cut6.wav", 
        "test/test_data/jay_zh.wav", 
        "test/test_data/jay_zh.wav", 
        "test/test_data/Andy_Lau_cut6.wav",
        
        "test/test_data/Andy_Lau_cut6.wav", 
        "test/test_data/jay_zh.wav", 
        "test/test_data/jay_zh.wav", 
        "test/test_data/Andy_Lau_cut6.wav"
    ]
    texts = [
        "一，大家好，我是刘德华，很高兴见到大家！",
        "二，我觉得这种运动其实不是说靠机会的，我觉得对每个人来讲，像我们歌手来讲，我觉得其实都是你要自己去努力，然后才可以达到自己的梦想",
        "三，大家好，我是刘德华，很高兴见到大家！",
        "四，大家好，我是周杰伦，今天给大家带来一首新歌。五，大家好，我是刘德华，很高兴见到大家！",
        
        "五，在一个阳光明媚的周末，我去了公园散步，看到了很多美丽的花朵和鸟儿",
        "六，我觉得这种运动其实不是说靠机会的，我觉得对每个人来讲，像我们歌手来讲，我觉得其实都是你要自己去努力，然后才可以达到自己的梦想",
        "七，大家好，我是刘德华，很高兴见到大家！",
        "八，大家好，我是周杰伦，今天给大家带来一首新歌。",
    ]
    
    async with aiohttp.ClientSession() as session:
        # Send two concurrent requests
        tasks = []
        for i, (audio_prompt, text) in enumerate(zip(audio_prompts, texts)):
            user_name = f"user{i+1}"
            payload = {
                "text": text,
                "audio_prompt": audio_prompt,
                "user_name": user_name
            }
            print(f"start {user_name}")
            
            task = asyncio.create_task(
                process_streaming_request(session, payload, user_name)
            )
            tasks.append(task)
        
        # Wait for all requests to complete
        await asyncio.gather(*tasks)

async def process_streaming_request(session, payload, user_name):
    """Process a single streaming request with timestamps"""
    print(f"\n=== Processing request for {user_name} ===")
    print(f"Text: {payload['text']}")
    print(f"Audio prompt: {payload['audio_prompt']}")
    
    start_time = time.time()
    
    async with session.post(
        "http://localhost:8000/process",
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=aiohttp.ClientTimeout(total=10)
    ) as response:
        print(f"Status for {user_name}: {response.status}")
        
        if response.status != 200:
            print(f"Error for {user_name}: {response.status}")
            return
        
        audio_chunks = []
        chunk_count = 0
        
        async for line in response.content:
            line = line.decode('utf-8').strip()
            if not line:
                continue
            
            chunk_count += 1
            current_time = time.time() - start_time
            print(f"Chunk {chunk_count} for {user_name} received at {current_time:.3f}s")
            
            if line.startswith("ERROR:"):
                print(f"Error for {user_name}: {line}")
                break
            
            audio_chunks.append(line)
        
        total_time = time.time() - start_time
        print(f"Total chunks for {user_name}: {chunk_count}")
        print(f"Total time for {user_name}: {total_time:.3f}s")
        
        # Save audio
        output_filename = f"test_realtime_{user_name}.wav"
        save_audio_chunks(audio_chunks, output_filename)

async def main():
    """Main function"""
    print("Testing real-time TTS streaming with timestamps...")
    await test_real_time_streaming()
    print("\nTest completed!")

if __name__ == "__main__":
    asyncio.run(main())
