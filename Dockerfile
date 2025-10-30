FROM nvcr.io/nvidia/tritonserver:24.07-py3
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 && apt-get clean
RUN pip install \
    torch \
    torchaudio \
    accelerate==0.25.0 \
    transformers==4.36.2 \
    tokenizers==0.15.0 \
    cn2an==0.5.22 \
    ffmpeg-python==0.2.0 \
    Cython==3.0.7 \
    g2p_en==2.1.0 \
    jieba==0.42.1 \
    keras==2.9.0 \
    numba==0.58.1 \
    numpy==1.26.2 \
    pandas==2.1.3 \
    matplotlib==3.8.2 \
    opencv-python==4.9.0.80 \
    vocos==0.1.0 \
    tensorboard==2.9.1 \
    omegaconf==2.3.0 \
    sentencepiece==0.2.0 \
    librosa==0.10.1 \
    gradio==4.44.0 \
    tqdm==4.66.5 \
    WeTextProcessing==1.0.2 \
    pypinyin==0.50.0 \
    soundfile==0.12.1 \
    ToJyutping
COPY . /index-tts
RUN pip install -e /index-tts
WORKDIR /models
CMD ["tritonserver", "--model-repository=/models"]