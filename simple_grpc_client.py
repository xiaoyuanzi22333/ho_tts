import numpy as np
import tritonclient.grpc as grpcclient
from tritonclient.utils import InferenceServerException
import soundfile as sf
import time

def simple_streaming_test():
    client = grpcclient.InferenceServerClient(url="localhost:8011")
    
    audio_prompt = np.array([["/test_data/Donald_Trump_cut6.wav"]], dtype=np.string_)
    text_input = np.array([["Hello, this is a test."]], dtype=np.string_)
    
    inputs = [
        grpcclient.InferInput("audio_prompt_list", audio_prompt.shape, "BYTES"),
        grpcclient.InferInput("text_list", text_input.shape, "BYTES")
    ]
    inputs[0].set_data_from_numpy(audio_prompt)
    inputs[1].set_data_from_numpy(text_input)
    
    outputs = [grpcclient.InferRequestedOutput("audio_output")]
    
    print("Starting simple streaming test...")
    start_time = time.time()
    
    # 使用非流式推理作为对比
    print("Testing non-streaming inference first...")
    try:
        results = client.infer(model_name="indextts", inputs=inputs, outputs=outputs)
        audio_output = results.as_numpy("audio_output")
        print(f"Non-streaming result shape: {audio_output.shape}")
        sf.write("output_non_streaming.wav", audio_output[0], 24000)
        print("Non-streaming inference successful")
    except Exception as e:
        print(f"Non-streaming inference failed: {e}")
    
    # 现在测试流式推理
    print("\nTesting streaming inference...")
    
    # 创建回调函数
    received_chunks = []
    received_errors = []
    stream_completed = False
    
    def callback(result, error):
        if error:
            received_errors.append(error)
            print(f"Received error: {error}")
        else:
            received_chunks.append(result)
            print(f"Received chunk {len(received_chunks)}")
    
    try:
        client.start_stream(callback=callback)
        client.async_stream_infer(model_name="indextts", inputs=inputs, outputs=outputs)
        
        # 等待结果
        timeout = 60  # 增加超时时间
        start_wait = time.time()
        
        while time.time() - start_wait < timeout and not stream_completed:
            if received_errors:
                print(f"Stream failed with error: {received_errors[0]}")
                break
            
            if received_chunks:
                # 处理所有收到的chunks
                for i, result in enumerate(received_chunks):
                    if i >= len(received_chunks):
                        break
                    
                    response = result.get_response()
                    print(f"Chunk {i+1} parameters: {response.parameters}")
                    
                    # 检查是否为最终响应
                    if hasattr(response, 'parameters') and response.parameters:
                        final = response.parameters.get("triton_final_response", None)
                        if final and final.bool_param:
                            print("Received final response")
                            stream_completed = True
                            break
                    
                    # 获取音频数据
                    audio_chunk = result.as_numpy("audio_output")
                    print(f"Chunk {i+1} audio shape: {audio_chunk.shape}")
                
                # 移除已处理的chunks
                received_chunks.clear()
            
            time.sleep(0.1)  # 稍微增加延迟
        
        if time.time() - start_wait >= timeout:
            print("Timeout waiting for streaming response")
        
    except Exception as e:
        print(f"Error during streaming: {e}")
    finally:
        client.stop_stream()
    
    end_time = time.time()
    print(f"Total time: {end_time - start_time:.3f}s")

if __name__ == "__main__":
    simple_streaming_test()
