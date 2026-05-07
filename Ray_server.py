import asyncio
import os
import ray
from ray import serve
import torch
import scipy.io.wavfile
import io
import numpy as np
from uuid import uuid4
import base64
from fastapi import FastAPI, HTTPException, Request, Body
from starlette.requests import Request
from starlette.responses import StreamingResponse
from pydantic import BaseModel
from indextts.infer import IndexTTS
import time
import argparse

parser = argparse.ArgumentParser(description='Ray Serve TTS service')
parser.add_argument('--num_replicas', type=int, default=2, help='Number of replicas')
parser.add_argument('--total_num_gpus', type=int, default=1, help='Total number of GPUs')
parser.add_argument('--max_batch_size', type=int, default=8, help='Maximum batch size')
parser.add_argument('--batch_wait_timeout_s', type=float, default=0.05, help='Batch wait timeout')
parser.add_argument('--server_port', type=int, default=8888, help='Server port')
parser.add_argument('--load-zh-normal', action='store_true', default=False, help='Load zh normal model')
parser.add_argument('--load-zh-stream', action='store_true', default=False, help='Load zh stream model')
parser.add_argument('--load-yue-normal', action='store_true', default=False, help='Load yue normal model')
parser.add_argument('--load-yue-stream', action='store_true', default=False, help='Load yue stream model')
parser.add_argument('--load-ja-normal', action='store_true', default=False, help='Load ja normal model')
parser.add_argument('--load-ja-stream', action='store_true', default=False, help='Load ja stream model')
parser.add_argument('--load-malay-normal', action='store_true', default=False, help='Load malay normal model')
parser.add_argument('--load-malay-stream', action='store_true', default=False, help='Load malay stream model')



args: argparse.Namespace = parser.parse_args()
NUM_REPLICAS: int = args.num_replicas
TOTAL_NUM_GPUS: int = args.total_num_gpus
MAX_BATCH_SIZE: int = args.max_batch_size
BATCH_WAIT_TIMEOUT_S: float = args.batch_wait_timeout_s
SERVER_PORT: int = args.server_port
LOAD_ZH_NORMAL: bool = args.load_zh_normal
LOAD_ZH_STREAM: bool = args.load_zh_stream
LOAD_YUE_NORMAL: bool = args.load_yue_normal
LOAD_YUE_STREAM: bool = args.load_yue_stream
LOAD_JA_NORMAL: bool = args.load_ja_normal
LOAD_JA_STREAM: bool = args.load_ja_stream



# Initialize Ray with verbose logging
ray.init(ignore_reinit_error=True, log_to_driver=True)

# Initialize FastAPI app for Ray Serve
app = FastAPI()

# Define the Ray Serve deployment



@serve.deployment(
    name="TTSServe",
    num_replicas=NUM_REPLICAS,
    ray_actor_options={"runtime_env": {"pip": ["torch", "scipy", "numpy", "pydantic", "fastapi"]}, 
        "num_gpus": TOTAL_NUM_GPUS/NUM_REPLICAS if torch.cuda.is_available() else 0
    },
    max_ongoing_requests=MAX_BATCH_SIZE*NUM_REPLICAS,
)
@serve.ingress(app)
class TTSServe:
    def __init__(self):
        print("Initializing TTSServe...")
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Using device: {self.device}")
        try:
            # 常规语言模型
            if LOAD_ZH_NORMAL:# 中文
                self.tts_normal = IndexTTS(
                    cfg_path="checkpoints/config.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_normal = None
                
            if LOAD_YUE_NORMAL: # 粤语
                self.tts_yue = IndexTTS(
                    cfg_path="checkpoints/config_yue.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt_tuned_yue.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_yue = None
                
            if LOAD_JA_NORMAL: # 日语
                self.tts_ja = IndexTTS(
                    cfg_path="checkpoints/config_ja.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt_tuned_ja.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_ja = None
            
            if LOAD_MALAY_NORMAL: # 马来语
                self.tts_malay = IndexTTS(
                    cfg_path="checkpoints/config_malay.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt_tuned_malay.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_malay = None
            
            # 流式语言模型
            if LOAD_ZH_STREAM: # 中文流式
                self.tts_normal_stream = IndexTTS(
                    cfg_path="checkpoints/config.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_normal_stream = None
            if LOAD_YUE_STREAM: # 粤语流式
                self.tts_yue_stream = IndexTTS(
                    cfg_path="checkpoints/config_yue.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt_tuned_yue.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_yue_stream = None
            
            if LOAD_JA_STREAM: # 日语流式
                self.tts_ja_stream = IndexTTS(
                    cfg_path="checkpoints/config_ja.yaml",
                    model_dir="checkpoints",
                    gpt_ckpt="checkpoints/gpt_tuned_ja.pth",
                    is_fp16=True,
                    use_cuda_kernel=True
                )
            else:
                self.tts_ja_stream = None
            
            print("IndexTTS model loaded successfully")
        except Exception as e:
            print(f"Failed to load IndexTTS: {str(e)}")
            raise
        self.pre_hot()

    class TTSRequest(BaseModel):
        text: str
        lang: str = "EN"
        user_name: str = "default_user"

    @app.get("/test_server")
    async def test_server(self):
        return {"message": "Connect to Server"}

    @app.post("/generate_tts")
    async def generate_tts(self, request: TTSRequest):
        if not all([request.text, request.lang]):
            raise HTTPException(status_code=400, detail="Missing required parameters: text, lang")
        
        print(request.user_name)
        print(request.text)
        print(request.lang)
        
        if request.user_name == "default_user":
            raise HTTPException(status_code=400, detail="please prompt a user name")
        
        audio_prompt = f"wavs/{request.user_name}.wav"
        if not os.path.exists(audio_prompt):
            raise HTTPException(status_code=400, detail="please use a valid user name")

        params_generation = {
            "audio_prompt": audio_prompt,
            "text": request.text,
            "lang": request.lang,
            "output_path": f"gen_temp_{uuid4()}.wav"
        }

        try:
            if request.lang != "yue":
                audio = self.tts_normal.infer(**params_generation)
            else:
                audio = self.tts_yue.infer_yue(**params_generation)
            buffer = io.BytesIO()
            scipy.io.wavfile.write(buffer, 24000, audio)
            buffer.seek(0)
            
            return StreamingResponse(
                buffer,
                media_type="audio/wav",
                headers={"Content-Disposition": 'attachment; filename="output_voice.wav"'}
            )
        except Exception as e:
            print(f"Error in generate_tts: {str(e)}")
            self.handle_exception(e)
            raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")



    def generate_wav_stream(self, generator, batch_size, sample_rate=24000):
        try:
            for audio_chunk, actual_lengths in generator:
                base64_string_list = []
                for i in range(batch_size):
                    # Extract individual audio chunk for each batch item
                    audio_data = audio_chunk[i].cpu().detach().to(torch.float32).numpy().astype(np.float32)
                    audio_int16 = audio_data.astype(np.int16)
                    byte_data = audio_int16.tobytes()
                    base64_string = base64.b64encode(byte_data).decode('utf-8') + '\n'
                    base64_string_list.append(base64_string)
                yield base64_string_list
                print("yielding base64_string_list")
            yield ["END\n"] * batch_size
        except Exception as e:
            print(f"Error in generate_wav_stream: {str(e)}")
            raise

    
    @serve.batch(max_batch_size=MAX_BATCH_SIZE, batch_wait_timeout_s=BATCH_WAIT_TIMEOUT_S)
    async def stream_inference_batch(self, request: list[TTSRequest]):
        print(f"Processing stream_inference batch with {len(request)} requests")
        # Validate all requests
        for i, req in enumerate(request):
            if not all([req.text, req.lang]):
                raise HTTPException(status_code=400, detail=f"Missing required parameters: text, lang for request {i}")
            
            if req.user_name == "default_user":
                raise HTTPException(status_code=400, detail=f"please prompt a user name for request {i}")
            
            audio_prompt = f"wavs/{req.user_name}.wav"
            if not os.path.exists(audio_prompt):
                raise HTTPException(status_code=400, detail=f"please use a valid user name for request {i}")
        
        # Prepare batch parameters for stream_generator_batch
        audio_prompt_list = []
        text_list = []
        lang_list = []
        
        for req in request:
            audio_prompt = f"wavs/{req.user_name}.wav"
            audio_prompt_list.append(audio_prompt)
            text_list.append(req.text)
            lang_list.append(req.lang)
        
        params_generation = {
            "audio_prompt_list": audio_prompt_list,
            "text_list": text_list,
            "lang_list": lang_list,
            "output_path": None,
            "verbose": False
        }
        
        try:
            generator = self.tts_normal_stream.stream_generator_batch(**params_generation)
            finished = [False] * len(request)
            # 直接在这里处理流式输出，避免额外的包装层
            for audio_chunk, actual_lengths in generator:
                # print("audio_chunk.shape: ", audio_chunk.shape)
                # print("actual_lengths: ", actual_lengths)
                base64_string_list = []
                for i in range(len(request)):
                    if finished[i]:
                        base64_string_list.append("END\n")
                        continue
                    # Extract individual audio chunk for each batch item
                    actual_length = actual_lengths[i]
                    audio_data = audio_chunk[i].cpu().detach().to(torch.float32).numpy().astype(np.float32)
                    if (actual_length+1)%20 != 0 and not finished[i]:
                        audio_data = audio_data[:,:(actual_length-1)%20*1024]
                        finished[i] = True
                    audio_int16 = audio_data.astype(np.int16)
                    byte_data = audio_int16.tobytes()
                    base64_string = base64.b64encode(byte_data).decode('utf-8') + '\n'
                    base64_string_list.append(base64_string)
                
                yield base64_string_list
                await asyncio.sleep(0.1)
            
            yield ["END\n"] * len(request)
        except Exception as e:
            print(f"Error in stream_inference_batch: {str(e)}")
            self.handle_exception(e)
    
    
    
    @serve.batch(max_batch_size=MAX_BATCH_SIZE, batch_wait_timeout_s=BATCH_WAIT_TIMEOUT_S)
    async def stream_inference_batch_yue(self, request: list[TTSRequest]):
        print(f"Processing stream_inference batch with {len(request)} requests")
        # Validate all requests
        for i, req in enumerate(request):
            if not all([req.text, req.lang]):
                raise HTTPException(status_code=400, detail=f"Missing required parameters: text, lang for request {i}")
            
            if req.user_name == "default_user":
                raise HTTPException(status_code=400, detail=f"please prompt a user name for request {i}")
            
            audio_prompt = f"wavs/{req.user_name}.wav"
            if not os.path.exists(audio_prompt):
                raise HTTPException(status_code=400, detail=f"please use a valid user name for request {i}")
        
        # Prepare batch parameters for stream_generator_batch
        audio_prompt_list = []
        text_list = []
        lang_list = []
        
        for req in request:
            audio_prompt = f"wavs/{req.user_name}.wav"
            audio_prompt_list.append(audio_prompt)
            text_list.append(req.text)
            lang_list.append(req.lang)
        
        params_generation = {
            "audio_prompt_list": audio_prompt_list,
            "text_list": text_list,
            "lang_list": lang_list,
            "output_path": None,
            "verbose": False
        }
        
        # print("Batch params_generation:")
        # print(f"audio_prompt_list: {audio_prompt_list}")
        # print(f"text_list: {text_list}")
        
        try:
            generator = self.tts_yue_stream.stream_generator_batch(**params_generation)
            finished = [False] * len(request)
            # 直接在这里处理流式输出，避免额外的包装层
            for audio_chunk, actual_lengths in generator:
                # print("audio_chunk.shape: ", audio_chunk.shape)
                # print("actual_lengths: ", actual_lengths)
                base64_string_list = []
                for i in range(len(request)):
                    if finished[i]:
                        base64_string_list.append("END\n")
                        continue
                    # Extract individual audio chunk for each batch item
                    actual_length = actual_lengths[i]
                    audio_data = audio_chunk[i].cpu().detach().to(torch.float32).numpy().astype(np.float32)
                    if (actual_length+1)%20 != 0 and not finished[i]:
                        audio_data = audio_data[:,:(actual_length-1)%20*1024]
                        finished[i] = True
                    audio_int16 = audio_data.astype(np.int16)
                    byte_data = audio_int16.tobytes()
                    base64_string = base64.b64encode(byte_data).decode('utf-8') + '\n'
                    base64_string_list.append(base64_string)
                
                yield base64_string_list
                await asyncio.sleep(0.1)
            
            yield ["END\n"] * len(request)
        except Exception as e:
            print(f"Error in stream_inference_batch: {str(e)}")
            self.handle_exception(e)
        
    
    @app.post("/stream_inference")
    async def stream_inference(self, request: TTSRequest = Body(...)):
        print(f"Processing stream_inference request: {request}")
        
        # Validate request before starting streaming response
        if not all([request.text, request.lang]):
            raise HTTPException(status_code=400, detail="Missing required parameters: text, lang")
        
        if request.user_name == "default_user":
            raise HTTPException(status_code=400, detail="please prompt a user name")
        
        audio_prompt = f"wavs/{request.user_name}.wav"
        if not os.path.exists(audio_prompt):
            raise HTTPException(status_code=400, detail="please use a valid user name")
        
        output = self.stream_inference_batch(request)
        return StreamingResponse(
            output,
            status_code=200,
            media_type="text/plain",
        )


    @app.post("/stream_inference_yue")
    async def stream_inference_yue(self, request: TTSRequest = Body(...)):
        print(f"Processing stream_inference_yue request: {request}")
        
        # Validate request before starting streaming response
        if not all([request.text, request.lang]):
            raise HTTPException(status_code=400, detail="Missing required parameters: text, lang")
        
        if request.user_name == "default_user":
            raise HTTPException(status_code=400, detail="please prompt a user name")
        
        audio_prompt = f"wavs/{request.user_name}.wav"
        if not os.path.exists(audio_prompt):
            raise HTTPException(status_code=400, detail="please use a valid user name")
        
        output = self.stream_inference_batch_yue(request)
        return StreamingResponse(
            output,
            status_code=200,
            media_type="text/plain",
        )
    
    
    @serve.batch(max_batch_size=MAX_BATCH_SIZE, batch_wait_timeout_s=BATCH_WAIT_TIMEOUT_S)
    async def stream_inference_batch_ja(self, request: list[TTSRequest]):
        print(f"Processing ja stream_inference batch with {len(request)} requests")
        # Validate all requests
        for i, req in enumerate(request):
            if not all([req.text, req.lang]):
                raise HTTPException(status_code=400, detail=f"Missing required parameters: text, lang for request {i}")
            
            if req.user_name == "default_user":
                raise HTTPException(status_code=400, detail=f"please prompt a user name for request {i}")
            
            audio_prompt = f"wavs/{req.user_name}.wav"
            if not os.path.exists(audio_prompt):
                raise HTTPException(status_code=400, detail=f"please use a valid user name for request {i}")
        
        # Prepare batch parameters for stream_generator_batch
        audio_prompt_list = []
        text_list = []
        lang_list = []
        
        for req in request:
            audio_prompt = f"wavs/{req.user_name}.wav"
            audio_prompt_list.append(audio_prompt)
            text_list.append(req.text)
            lang_list.append(req.lang)
        
        params_generation = {
            "audio_prompt_list": audio_prompt_list,
            "text_list": text_list,
            "lang_list": lang_list,
            "output_path": None,
            "verbose": False
        }
        
        # print("Batch params_generation:")
        # print(f"audio_prompt_list: {audio_prompt_list}")
        # print(f"text_list: {text_list}")
        
        try:
            generator = self.tts_ja_stream.stream_generator_batch(**params_generation)
            finished = [False] * len(request)
            # 直接在这里处理流式输出，避免额外的包装层
            for audio_chunk, actual_lengths in generator:
                # print("audio_chunk.shape: ", audio_chunk.shape)
                # print("actual_lengths: ", actual_lengths)
                base64_string_list = []
                for i in range(len(request)):
                    if finished[i]:
                        base64_string_list.append("END\n")
                        continue
                    # Extract individual audio chunk for each batch item
                    actual_length = actual_lengths[i]
                    audio_data = audio_chunk[i].cpu().detach().to(torch.float32).numpy().astype(np.float32)
                    if (actual_length+1)%20 != 0 and not finished[i]:
                        audio_data = audio_data[:,:(actual_length-1)%20*1024]
                        finished[i] = True
                    audio_int16 = audio_data.astype(np.int16)
                    byte_data = audio_int16.tobytes()
                    base64_string = base64.b64encode(byte_data).decode('utf-8') + '\n'
                    base64_string_list.append(base64_string)
                
                yield base64_string_list
                await asyncio.sleep(0.1)
            
            yield ["END\n"] * len(request)
        except Exception as e:
            print(f"Error in stream_inference_batch_ja: {str(e)}")
            self.handle_exception(e)
    
    @app.post("/stream_inference_ja")
    async def stream_inference_ja(self, request: TTSRequest = Body(...)):
        print(f"Processing stream_inference_ja request: {request}")
        
        # Validate request before starting streaming response
        if not all([request.text, request.lang]):
            raise HTTPException(status_code=400, detail="Missing required parameters: text, lang")
        
        if request.user_name == "default_user":
            raise HTTPException(status_code=400, detail="please prompt a user name")
        
        audio_prompt = f"wavs/{request.user_name}.wav"
        if not os.path.exists(audio_prompt):
            raise HTTPException(status_code=400, detail="please use a valid user name")
        
        output = self.stream_inference_batch_ja(request)
        return StreamingResponse(
            output,
            status_code=200,
            media_type="text/plain",
        )









    @app.post('/register_user')
    async def register_user(self, request: Request):
        try:
            data = await request.json()
            user_name = data.get('user_name')
            audio_base64 = data.get('audio_base64')
            
            if not user_name:
                raise HTTPException(status_code=400, detail="User name is required")
            
            if not audio_base64:
                raise HTTPException(status_code=400, detail="Audio data is required")
            
            # 确保wavs文件夹存在
            wavs_dir = "wavs"
            if not os.path.exists(wavs_dir):
                os.makedirs(wavs_dir)
                print(f"Created directory: {wavs_dir}")
            
            # 解码base64音频数据
            try:
                audio_bytes = base64.b64decode(audio_base64)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid base64 audio data: {str(e)}")
            
            # 保存音频文件
            audio_file_path = os.path.join(wavs_dir, f"{user_name}.wav")
            
            try:
                with open(audio_file_path, 'wb') as f:
                    f.write(audio_bytes)
                print(f"Audio saved successfully to: {audio_file_path}")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to save audio file: {str(e)}")
            
            return {
                "message": "User registered successfully",
                "user_name": user_name,
                "audio_file": audio_file_path,
                "file_size": len(audio_bytes)
            }
            
        except HTTPException as e:
            print(f"HTTPException in register_user: {str(e)}")
            raise
        except Exception as e:
            print(f"Error in register_user: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

    # Custom exception handler should be defined outside the class or handled differently in Ray Serve
    def handle_exception(self, exc: Exception):
        """Internal exception handler for the class"""
        print(f"Exception caught in TTSServe: {str(exc)}")
        if isinstance(exc, RuntimeError) and "CUDA error: device-side assert triggered" in str(exc):
            print(f"Critical CUDA error detected: {str(exc)}. Shutting down server.")
            os._exit(1)
        raise exc  # Re-raise the exception to let Ray Serve handle it

    def pre_hot(self):
        text_list = ["This is a test"] * MAX_BATCH_SIZE
        audio_prompt_list = ["wavs/Donald_Trump.wav"] * MAX_BATCH_SIZE
        if LOAD_ZH_NORMAL:
            self.tts_normal.infer_batch(text_list=text_list, audio_prompt_list=audio_prompt_list,
                            output_path=None, sentences_bucket_max_size=MAX_BATCH_SIZE)
        if LOAD_YUE_NORMAL:
            self.tts_yue.infer_batch(text_list=text_list, audio_prompt_list=audio_prompt_list,
                                output_path=None, sentences_bucket_max_size=MAX_BATCH_SIZE)
        if LOAD_ZH_STREAM:
            self.tts_normal_stream.infer_batch(text_list=text_list, audio_prompt_list=audio_prompt_list,
                            output_path=None, sentences_bucket_max_size=MAX_BATCH_SIZE)
        if LOAD_YUE_STREAM:
            self.tts_yue_stream.infer_batch(text_list=text_list, audio_prompt_list=audio_prompt_list,
                            output_path=None, sentences_bucket_max_size=MAX_BATCH_SIZE)
        if LOAD_JA_NORMAL:
            self.tts_ja.infer_batch(text_list=text_list, audio_prompt_list=audio_prompt_list,
                            output_path=None, sentences_bucket_max_size=MAX_BATCH_SIZE)
        if LOAD_JA_STREAM:
            self.tts_ja_stream.infer_batch(text_list=text_list, audio_prompt_list=audio_prompt_list,
                            output_path=None, sentences_bucket_max_size=MAX_BATCH_SIZE)









if __name__ == "__main__":
    # Start Ray Serve with explicit port
    serve.start(http_options={"port": SERVER_PORT, "host": "0.0.0.0"})
    # Deploy the TTS service
    try:
        serve.run(TTSServe.bind(), name="TTSServe")
        print(f"Ray Serve TTS service is running. Access it at http://10.233.120.6:{SERVER_PORT}")
    except Exception as e:
        print(f"Deployment failed: {str(e)}")
        raise
    # Keep the script running
    import time
    while True:
        time.sleep(1)