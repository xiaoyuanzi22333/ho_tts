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
import torchaudio


device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
tts = IndexTTS(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", is_fp16=True, use_cuda_kernel=True)

params_generation = {
    "audio_prompt": "test_data/Donald_Trump_cut6.wav",
    "text": "we know technology is advancing quickly, but AI is moving even faster",
    "lang": "EN"
}


generator = tts.stream_generator(**params_generation)
output_path = "gen_stream_tester.wav"

sampling_rate = 24000
wavs = []
for wav_chunk in generator:
    wavs.append(wav_chunk)
    print("wav_chunk.shape: ", wav_chunk.shape)
    print("wav_chunk max: ", wav_chunk.max())
    print("wav_chunk min: ", wav_chunk.min())
wav = torch.cat(wavs, dim=1)
wav_length = wav.shape[-1] / sampling_rate

# save audio
wav = wav.cpu()  # to cpu
# 直接保存音频到指定路径中
if os.path.isfile(output_path):
    os.remove(output_path)
    print(">> remove old wav file:", output_path)
if os.path.dirname(output_path) != "":
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
torchaudio.save(output_path, wav.type(torch.int16), sampling_rate)
print(">> wav file saved to:", output_path)