<h1> Index TTS Readme </h1>

### prepare environment
```bash
conda create -n index-tts python=3.10
conda activate index-tts
conda install -c conda-forge ffmpeg

pip install torch torchvision torchaudio
pip install -e .
```



### model download
```bash
sh model_download.sh
```


### start server
```bash
uvicorn inference_api:app --port 9999 --host 0.0.0.0
```


### api tester
```bash
python use_inference_api.py
```