import requests
import numpy as np
import scipy.io.wavfile
import io
import logging
from urllib.parse import urlencode
import wave
import time
import base64
import json
import socket

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fetch_tts_stream(url, params, output_path, chunk_size=51200, nchannels=1, sampwidth=2, framerate=24000):
    """
    Fetch audio stream from TTS API and save as a WAV file.
    
    Args:
        url (str): API endpoint URL
        params (dict): Query parameters for the API
        output_path (str): Path to save the output WAV file
        chunk_size (int): Size of chunks to read from the stream
    """
    start_time = time.time()
    # Send streaming request
    headers = {"Content-Type": "application/json"}
    with requests.post(url, data=json.dumps(params),headers=headers, stream=True) as response:
        print(response.status_code)
        if response.status_code == 500 or response.status_code == 21:
            exit()
        
        # Initialize buffer to collect audio data
        audio_chunks = []
        
        # Iterate over the response chunks
        # for chunk in response.iter_content(chunk_size=chunk_size):
        for chunk in response.iter_lines(decode_unicode=True):
            if chunk:
                if len(chunk) == 3 and chunk == "END":
                    print("end chunk")
                    break
                print(time.time() - start_time)
                start_time = time.time()
                decoded_chunk = base64.b64decode(chunk)
                print("Decoded chunk size:", len(decoded_chunk))
                audio_chunks.append(decoded_chunk)
        
        # Combine all chunks
        print("Total audio chunks received:", len(audio_chunks))
        full_audio = b''.join(audio_chunks)
        print("Total audio size in bytes:", len(full_audio))
        
        nframes = len(full_audio) // (sampwidth * nchannels)
        print("nframes:", nframes)
            
        # Create new WAV file with updated header
        with wave.open(output_path, 'wb') as wav_file:
            wav_file.setnchannels(nchannels)
            wav_file.setsampwidth(sampwidth)
            wav_file.setframerate(framerate)
            wav_file.setnframes(nframes)
            wav_file.writeframes(full_audio)
        
        print(f"Audio saved successfully to {output_path}")







if __name__ == "__main__":
    while True:
        # API endpoint
        hostname = socket.gethostname()
        # ip = socket.gethostbyname(hostname)
        ip = "localhost"
        api_url = f"http://{ip}:9999/stream_inference"
        # Query parameters
        params = {
            # "text": "仲試咗啲新鮮嘅街頭小食，感覺真係好開心!",
            "text": "We know technology is advancing quickly, but AI is moving even faster",
            # "text": "喺呢個陽光明媚嘅周末，我哋一家人去咗維多利亞公園散步，仲試咗啲新鮮嘅街頭小食，感覺真係好開心!",
            "lang": "en",
            "user_name": "Donald_Trump_cut6",
            # "sample_steps": 8,
        }

        # Output file path
        output_wav = "output_raw_streamed.wav"
        fetch_tts_stream(api_url, params, output_wav)
        break
