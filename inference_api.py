import os
import sys
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import torch
import scipy.io.wavfile
import io
import wave
from fastapi import FastAPI, Query, HTTPException, Request, Response, Body
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from pydantic import BaseModel
import numpy as np
from uuid import uuid4
import base64
from indextts.infer import IndexTTS

app = FastAPI()

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
tts = IndexTTS(cfg_path="checkpoints/config_origin.yaml", model_dir="checkpoints", is_fp16=True, use_cuda_kernel=True)


class TTSRequest(BaseModel):
    text: str
    lang: str = "EN"
    user_name: str = "default_user"


@app.get("/test_server")
async def test_server():
    return {"message": "Connect to Server"}

@app.get("/generate_tts")
async def generate_tts(request: TTSRequest = Body(...)):
    if not all([request.text, request.lang]):
        raise HTTPException(status_code=400, detail="Missing required parameters: text, lang")
    
    if request.user_name == "default_user":
        raise HTTPException(status_code=400, detail="please prompt a user name")
    
    audio_prompt = "wavs/" + str(request.user_name) + ".wav"
    if not os.path.exists(audio_prompt):
        raise HTTPException(status_code=400, detail="please use a valid user name")
    # Prepare inference parameters
    params_generation = {
        "audio_prompt": audio_prompt,
        "text": request.text,
        "lang": request.lang,
        "output_path": "gen_temp.wav"
    }

    # Generate audio
    audio = tts.infer(**params_generation)
    
    buffer = io.BytesIO()
    scipy.io.wavfile.write(buffer, 24000, audio)
    buffer.seek(0)
    # Return WAV audio stream
    return StreamingResponse(
        buffer,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'attachment; filename="output_voice.wav"'
        }
    )





# async def generate_wav_stream(generator, sample_rate=24000):
def generate_wav_stream(generator, sample_rate=24000):
    """Generate a continuous WAV audio stream from the audio generator."""
    # Process each audio chunk
    try:
        for audio_chunk in generator:
            # Convert to numpy float32 array
            audio_data = audio_chunk.cpu().detach().to(torch.float32).numpy().astype(np.float32)
            print(f"Chunk: size={len(audio_data)}")
            
            # Convert float32 to int16
            audio_int16 = (audio_data).astype(np.int16)
            # Yield raw audio data (no additional WAV headers)
            byte_data = audio_int16.tobytes()
            base64_string = base64.b64encode(byte_data).decode('utf-8') + '\n'
            yield base64_string
        yield "END\n"

    finally:
        torch.cuda.empty_cache()
        print("GPU memory cleared after streaming")



@app.post("/stream_inference")
async def stream_inference(request: TTSRequest = Body(...)):
    if not all([request.text, request.lang]):
        raise HTTPException(status_code=400, detail="Missing required parameters: text, lang")
    
    if request.user_name == "default_user":
        raise HTTPException(status_code=400, detail="please prompt a user name")
    
    audio_prompt = "wavs/" + str(request.user_name) + ".wav"
    if not os.path.exists(audio_prompt):
        raise HTTPException(status_code=400, detail="please use a valid user name")
    # Prepare inference parameters
    params_generation = {
        "audio_prompt": audio_prompt,
        "text": request.text,
        "lang": request.lang
    }

    # Generate audio
    generator = tts.stream_generator(**params_generation)
    # Return WAV audio stream
    return StreamingResponse(
        generate_wav_stream(generator),
        media_type="text/plain",
        headers={
            'Content-Disposition': 'inline; filename=streamed_audio.wav'
        }
    )
    
# Custom exception handler
@app.exception_handler(Exception)
async def custom_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, RuntimeError) and "CUDA error: device-side assert triggered" in str(exc):
        print(f"Critical CUDA error detected: {str(exc)}. Shutting down server.")
        exit(1)  # Terminate the process
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8107)