from concurrent.futures import ThreadPoolExecutor
import json
import sys
import os

from indextts.gpt.model import UnifiedVoice

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# print(sys.path)

import time
import pandas as pd
import numpy as np
import torch
import torch.utils.data.dataset
import torchaudio
import librosa
import torch.nn as nn
from indextts.utils.feature_extractors import MelSpectrogramFeatures
from indextts.utils.front import TextNormalizer, TextTokenizer

import ToJyutping
import re
from cantonese import g2p, text_normalize
import pysrt
from tqdm import tqdm
from yue_vocab import yue_symbols


cfg_path = "checkpoints/config.yaml"
dvae_path = "checkpoints/dvae.pth"

punctuation = ["!", "?", "…", ",", ".", ","]  # @是SP停顿
punctuation.append("-")


device = "cuda" if torch.cuda.is_available() else "cpu"


def custom_text_codes_generation(text: str):
    """Generate text codes from a given text."""
    # tts = IndexTTS(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", is_fp16=True, use_cuda_kernel=True)
    normalizer = TextNormalizer()
    normalizer.load()
    tokenizer = TextTokenizer("checkpoints/bpe_seperate.model", normalizer)
    text_tokens_list = tokenizer.tokenize(text)
    text_tokens = tokenizer.convert_tokens_to_ids(text_tokens_list)
    # print("text_tokens: ", text_tokens)
    return text_tokens


def process_prompt_audio(audio_prompt: str):
    audio, sr = torchaudio.load(audio_prompt)
    audio = torch.mean(audio, dim=0, keepdim=True)
    if audio.shape[0] > 1:
        audio = audio[0].unsqueeze(0)
    audio = torchaudio.transforms.Resample(sr, 24000)(audio)
    cond_mel = MelSpectrogramFeatures()(audio).to(device)

    return audio, cond_mel


def process_file(wav_file, root_path):
    """处理单个 MP3 文件及其对应的 JSON 文件"""
    # print("wav file: ", wav_file)
    # print("root path: ", root_path)
    try:
        basename = os.path.basename(wav_file)
        meta_file = wav_file
        if basename.endswith(".mp3"):
            meta_file = meta_file[:-5] + ".json"
        else:
            wav_file = wav_file[:-5] + ".mp3"
        with open(meta_file, "r") as f:
            meta_data = json.load(f)
        # wav_file = "/home/jovyan/work/huangbaixiang/coqui-ai-TTS/output_audio_tester.wav"
        speaker_name = meta_data["speaker"]
        # speaker_name = "DTP"
        text = meta_data["text"]
        # text = "We know technology is advancing quickly, but AI is moving even faster"
        duration = meta_data["duration"]
        # duration = 6
        # exceed the maximum of BPE
        if len(text) >= 250:
            return None
        if duration >= 12:
            return None
        # print("wav_file: ", wav_file)
        return {
            "audio_file": wav_file,
            "text": text,
        }
    except Exception as e:
        print(f"Error processing {wav_file}: {e}")
        return None


def emilia_en_filter_formatter(root_path="/home/jovyan/work/huangbaixiang/Emilia_dataset/output0_good_sample.csv", meta_file=None, num_threads=8, **kwargs):
    start_time = time.perf_counter()
    df = pd.read_csv(root_path)
    pwd_list = df["FileName"].tolist()

    base_dir = "/home/jovyan/work/huangbaixiang/Emilia_dataset"

    items = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [
            executor.submit(
                process_file, (base_dir + json_file[1:]), root_path
            ) 
            for json_file in pwd_list
        ]
         # 收集结果
        for future in futures:
            result = future.result()
            if result is not None:
                items.append(result)
    
    total_time = time.perf_counter() - start_time
    print(f"Processed {len(items)} valid items in {total_time:.2f} seconds")
    return items


class zoeng_indextts_dataset(torch.utils.data.Dataset):
    
    def __init__(self, root_path="/home/jovyan/work/huangbaixiang/zoengjyutgaai/raw_data"):
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_seperate.model", self.normalizer)
        root_srt = os.path.join(root_path, "srt")
        root_wav = os.path.join(root_path, "wav")
        
        self.text_list = []
        self.wav_list = []
        for sub_wav in os.listdir(root_wav):
            sub_wav_path = os.path.join(root_wav, sub_wav)
            sub_srt_path = os.path.join(root_srt, sub_wav)

            for wav_folder in tqdm(os.listdir(sub_wav_path)):
                srt_file_path = os.path.join(sub_srt_path, wav_folder+".srt")
                subs = pysrt.open(srt_file_path, encoding='utf-8')
                wav_folder_path = os.path.join(sub_wav_path, wav_folder)
                for wav_file in os.listdir(wav_folder_path):
                    wav_ab_path = os.path.join(wav_folder_path, wav_file)
                    id = int(wav_file[-7:-4])
                    text = subs[id-1].text
                    
                    self.text_list.append(text)
                    self.wav_list.append(wav_ab_path)

        
    def __getitem__(self, index):
        audio_file = self.wav_list[index]
        text = self.text_list[index]
        
        wav, conditioning = process_prompt_audio(audio_file)
        norm_text = text_normalize(text)
        phones, w2p = g2p(norm_text)
        text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
        
        result = {
            "text": text_tokens,
            "wav": wav,
            # "audio": audio_tokens,
            "conditioning": conditioning.squeeze(0),
            "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
        }
        
        return result
        
        
    
    def __len__(self):
        return len(self.wav_list)
    
    
    def collate_fn(self, batch):
        B = len(batch)        
        batch = {k: [dic[k] for dic in batch] for k in batch[0]}
        
        batch["wav_lengths"] = torch.stack(batch["wav_lengths"])
        batch["text_lengths"] = torch.stack(batch["text_lengths"])
        batch['cond_lens'] = torch.stack(batch["cond_lens"])
        
        max_text_len = batch["text_lengths"].max()
        max_wav_len = batch["wav_lengths"].max()
        max_cond_len = batch["cond_lens"].max()
        
        text_padded = torch.IntTensor(B, max_text_len)
        wav_padded = torch.FloatTensor(B, 1, max_wav_len)
        cond_padded = torch.FloatTensor(B, 100, max_cond_len)
        
        text_padded = text_padded.zero_()
        wav_padded = wav_padded.zero_()
        cond_padded = cond_padded.zero_()
        
        for i in range(B):
            text = batch["text"][i]
            text_padded[i, : batch["text_lengths"][i]] = torch.IntTensor(text)
            wav = batch["wav"][i]
            wav_padded[i, :, : batch["wav_lengths"][i]] = torch.FloatTensor(wav)
            cond = batch["conditioning"][i]
            cond_padded[i, :, : batch["cond_lens"][i]] = torch.FloatTensor(cond.cpu())

        batch["wav"] = wav_padded
        batch["text"] = text_padded
        batch['conditioning'] = cond_padded
        
        #### dict_keys(['text(token)', 
        #               'wav(audio_wav)', 
        #               'conditioning (padded_mel_spec)', 
        #               'cond_lens', 'cond_idxs(no_use)', 'wav_lengths', 'text_lengths'])
        return batch
    





if __name__ == "__main__":
    dataset = zoeng_indextts_dataset()
    print("Dataset length: ", len(dataset))
    
    print(dataset[0])
    
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, collate_fn=dataset.collate_fn
    )
    
    for batch in data_loader:
        print("Batch: ", batch)
        import ipdb
        ipdb.set_trace()
        
    # batch['conditioning'] is a list not a tensor
    # need further process in the model
    # or padding in the collate_fn
        
        
    # dataset = zoeng_indextts_dataset()
    # print(len(dataset))
    # print(dataset[0]['text'])
    # import ipdb
    # ipdb.set_trace()
    
    # text = "嗰個讀書人見到噉嘅情景，不禁長歎一聲，眼都紅咗佢話："
    # norm_text = text_normalize(text)
    # phones, w2p = g2p(norm_text)
    
    # print(phones)
    # print(len(phones))
    # print(w2p)
    # print(len(w2p))
    
    # text = "YUN1 XUAN4 SHI4 , YI4 ZHONG3 GAN3 JUE2 ?????"
    # text_tokens = custom_text_codes_generation(text)
    # print(len(text_tokens))
    # print(text_tokens)
    
    # normalizer = TextNormalizer()
    # normalizer.load()
    # tokenizer = TextTokenizer("checkpoints/bpe_new.model", normalizer)
    # text_tokens = tokenizer.convert_tokens_to_ids(phones)
    
    # for i in range(len(phones)):
    #     print(text_tokens[i])
    #     print(phones[i])
    
    