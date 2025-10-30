import functools
import uuid
import numpy as np
import tritonclient.grpc as grpcclient

import tritonclient
import tritonclient.grpc as grpcclient_sync # Added sync client import
from tritonclient.utils import np_to_triton_dtype, InferenceServerException # Added InferenceServerException

import soundfile as sf
import time
import queue


# --- Added UserData and callback ---
class UserData:
    def __init__(self):
        self._completed_requests = queue.Queue()
        self._first_chunk_time = None
        self._start_time = None

    def record_start_time(self):
        self._start_time = time.time()

    def get_first_chunk_latency(self):
        if self._first_chunk_time and self._start_time:
            return self._first_chunk_time - self._start_time
        return None

def callback(user_data, result, error):
    if user_data._first_chunk_time is None and not error:
        user_data._first_chunk_time = time.time() # Record time of first successful chunk
    if error:
        user_data._completed_requests.put(error)
    else:
        user_data._completed_requests.put(result)
# --- End Added UserData and callback ---

def run_inference(audio_prompt_path, text, streaming=True):
    client = grpcclient_sync.InferenceServerClient(url="localhost:8011")
    
    audio_prompt = np.array([[audio_prompt_path]], dtype=np.string_)
    text_input = np.array([[text]], dtype=np.string_)
    
    inputs = [
        grpcclient_sync.InferInput("audio_prompt_list", audio_prompt.shape, "BYTES"),
        grpcclient_sync.InferInput("text_list", text_input.shape, "BYTES")
    ]
    inputs[0].set_data_from_numpy(audio_prompt)
    inputs[1].set_data_from_numpy(text_input)
    
    outputs = [grpcclient_sync.InferRequestedOutput("audio_output")]
    
    if not streaming:
        # 非流式单个推理没有任何问题现在
        results = client.infer(model_name="indextts", inputs=inputs, outputs=outputs)
        audio_output = results.as_numpy("audio_output")
        sf.write("output.wav", audio_output[0], 24000)
        print("Inference successful, output saved to output.wav")
    else:
        user_data = UserData()
        request_id = str(uuid.uuid4())
        user_data.record_start_time()
        client.start_stream(callback=functools.partial(callback, user_data))
        result = client.async_stream_infer(model_name="indextts", inputs=inputs, outputs=outputs, request_id=request_id)
        audios = []
        chunk_count = 0
        while True:
            try:
                # 添加超时机制
                result = user_data._completed_requests.get(timeout=10)
                print("chunk count: ", chunk_count)
                chunk_count += 1
                
                # TODO: DEBUG why this is not the final response
                # Temporarily trade error as final response
                if isinstance(result, InferenceServerException):
                    print(f"Received InferenceServerException: {result}")
                    break
                
                response = result.get_response()
                print(f"Response parameters: {response.parameters}")
                
                # TODO: DEBUG why this is not the final response
                if hasattr(response, 'parameters') and response.parameters:
                    final = response.parameters.get("triton_final_response", None)
                    print("final: ", final)
                    if final and final.bool_param:
                        print("Received final response")
                        break
                
                # 获取音频数据
                audio_chunk = result.as_numpy("audio_output")
                print(f"Audio chunk shape: {audio_chunk.shape}, size: {audio_chunk.size}")
                
                # 保存音频数据
                audio_chunk = audio_chunk.reshape(-1)
                print("audio_chunk: ", audio_chunk.shape)
                if audio_chunk.size > 0: # Only append non-empty chunks
                    audios.append(audio_chunk)
                    
            except queue.Empty:
                print("Timeout waiting for response")
                break
        
        client.stop_stream()
        end_time_total = time.time()
        
        # Combine all audio chunks
        if audios:
            print(f"Combining {len(audios)} audio chunks")
            combined_audio = np.concatenate(audios)
            print(f"Combined audio shape: {combined_audio.shape}")
            sf.write("output_streaming.wav", combined_audio, 24000)
            print("Streaming inference successful, output saved to output_streaming.wav")
        else:
            print("No audio chunks received")
        
        first_chunk_latency = user_data.get_first_chunk_latency()
        if first_chunk_latency:
            print(f"First chunk latency: {first_chunk_latency:.3f}s")
        print(f"Total time: {end_time_total - user_data._start_time:.3f}s")



if __name__ == "__main__":
    audio_prompt = "/test_data/Donald_Trump_cut6.wav"
    text = "On a vibrant spring morning, the adventurous quick brown fox gracefully leaps over the idle lazy dog, basking in the warm sunlight on a picturesque hill surrounded by blooming wildflowers and chirping birds."
    run_inference(audio_prompt, text)