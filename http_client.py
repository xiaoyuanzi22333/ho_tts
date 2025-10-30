import numpy as np
import tritonclient.http as httpclient
import soundfile as sf

def run_inference(audio_prompt_path, text, streaming=False):
    client = httpclient.InferenceClient(url="localhost:8000")
    
    audio_prompt = np.array([[audio_prompt_path]], dtype=np.string_)
    text_input = np.array([[text]], dtype=np.string_)
    
    inputs = [
        httpclient.InferInput("audio_prompt_list", audio_prompt.shape, "BYTES"),
        httpclient.InferInput("text_list", text_input.shape, "BYTES")
    ]
    inputs[0].set_data_from_numpy(audio_prompt)
    inputs[1].set_data_from_numpy(text_input)
    
    outputs = [httpclient.InferRequestedOutput("audio_output")]
    
    try:
        if streaming:
            # 流式模式：处理流式响应
            chunk_index = 0
            for response in client.infer_stream(model_name="indextts", inputs=inputs, outputs=outputs):
                if response.is_final_response():
                    print("Streaming complete")
                    break
                audio_output = response.as_numpy("audio_output")
                sf.write(f"output_chunk_{chunk_index}.wav", audio_output, 24000)
                print(f"Streaming chunk {chunk_index} saved to output_chunk_{chunk_index}.wav")
                chunk_index += 1
        else:
            # 非流式模式
            results = client.infer(model_name="indextts", inputs=inputs, outputs=outputs)
            audio_output = results.as_numpy("audio_output")
            sf.write("output.wav", audio_output, 24000)
            print("Inference successful, output saved to output.wav")
    except Exception as e:
        print(f"Inference failed: {str(e)}")

if __name__ == "__main__":
    audio_prompt = "/audio/Donald_Trump_cut6.wav"
    text = "Hello, this is a test."
    run_inference(audio_prompt, text, streaming=True)