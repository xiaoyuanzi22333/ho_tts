FROM nvcr.io/nvidia/tritonserver:24.07-py3
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 && apt-get clean
RUN pip install \
    torch \
    torchaudio \
    accelerate==0.25.0 \
    transformers==4.36.2 \
    tokenizers==0.15.0 \
    einops==0.8.1 \
    cn2an==0.5.22 \
    numpy==1.26.2 \
    matplotlib==3.8.2 \
    omegaconf==2.3.0 \
    sentencepiece==0.2.0 \
    tqdm==4.66.5 \
    WeTextProcessing==1.0.2 \
    pypinyin==0.50.0 \
    soundfile==0.12.1 \
    ToJyutping \
    epitran
COPY . /hotts
RUN pip install -e /hotts
WORKDIR /models
CMD ["tritonserver", "--model-repository=/models"]
