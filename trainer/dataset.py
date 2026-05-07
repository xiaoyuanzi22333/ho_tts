from concurrent.futures import ThreadPoolExecutor
import json
import random
import sys
import os
import polars as pl
from io import BytesIO
from torch.utils.data import Subset
from glob import glob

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
from japanese_processor import g2p as g2p_ja
from japanese_processor import ja_symbols
import epitran

cfg_path = "checkpoints/config.yaml"
dvae_path = "checkpoints/dvae.pth"

punctuation = ["!", "?", "…", ",", ".", ","]  # @是SP停顿
punctuation.append("-")


device = "cuda" if torch.cuda.is_available() else "cpu"


def merge_paths(path1, path2):
    """合并路径，处理重叠部分"""
    p1_parts = path1.split('/')
    p2_parts = path2.split('/')
    
    max_overlap = 0
    overlap_index = -1
    for i in range(len(p1_parts), 0, -1):
        p1_suffix = p1_parts[-i:]
        p2_prefix = p2_parts[:i]
        if p1_suffix == p2_prefix:
            max_overlap = i
            overlap_index = len(p1_parts) - i
            break
    
    merged = p1_parts[:overlap_index] + p2_parts
    return '/'.join(merged)


def custom_text_codes_generation(text: str, tokenizer: TextTokenizer):
    """Generate text codes from a given text."""
    # tts = IndexTTS(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", is_fp16=True, use_cuda_kernel=True)
    text_tokens_list = tokenizer.tokenize(text)
    text_tokens = tokenizer.convert_tokens_to_ids(text_tokens_list)
    # print("text_tokens: ", text_tokens)
    return text_tokens


def process_prompt_audio(audio_prompt: str, use_crop=True, start_time=None, end_time=None):
    audio, sr = torchaudio.load(audio_prompt)
    
    if start_time is not None and end_time is not None:
        audio = audio[:, int(start_time*sr):int(end_time*sr)]
    
    audio = torch.mean(audio, dim=0, keepdim=True)
    if audio.shape[0] > 1:
        audio = audio[0].unsqueeze(0)
    audio = torchaudio.transforms.Resample(sr, 24000)(audio)
    
    if use_crop:
        if audio.shape[-1] > 24000*5 and np.random.random() < 0.9:   # 90% of the time, randomly crop a portion of the audio
            min_length = audio.shape[-1] // 5
            max_length = int(audio.shape[-1] * 3 / 5)
            random_length = np.random.randint(min_length, max_length + 1)
            
            max_start = audio.shape[-1] - random_length
            random_start = np.random.randint(0, max_start + 1)
            
            audio_prompt = audio[:, random_start:random_start+random_length]
        else:
            audio_prompt = audio
    else:
        audio_prompt = audio
        
    cond_mel = MelSpectrogramFeatures()(audio_prompt).to(device)
    raw_mel = MelSpectrogramFeatures()(audio).to(device)

    return audio, raw_mel, cond_mel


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


class Emilia_indextts_dataset(torch.utils.data.Dataset):
    
    def __init__(self, root_path):
        self.items = emilia_en_filter_formatter(root_path)
        
        
    def __getitem__(self, index):
        item = self.items[index]
        audio_file = item["audio_file"]
        text = item["text"]
        
        wav, raw_mel, conditioning = process_prompt_audio(audio_file)
        text_tokens = custom_text_codes_generation(text)
        
        result = {
            "text": text_tokens,
            "wav": wav,
            # "audio": audio_tokens,
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
            "conditioning": conditioning.squeeze(0),
            "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "audio_file": audio_file,
        }
        
        return result
        
        
    
    
    def __len__(self):
        return len(self.items)
    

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

        
    def __getitem__(self, index, enable_cross_match=True):
        audio_file = self.wav_list[index]
        text = self.text_list[index]
        
        wav, raw_mel, conditioning = process_prompt_audio(audio_file)
        if enable_cross_match:
            random_index = np.random.randint(0, len(self.wav_list))
            _, _, conditioning = process_prompt_audio(self.wav_list[random_index])
            
        norm_text = text_normalize(text)
        phones, w2p = g2p(norm_text)
        text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
        
        result = {
            "text": text_tokens,
            "wav": wav,
            # "audio": audio_tokens,
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
            "conditioning": conditioning.squeeze(0),
            "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
        }
        
        return result
        
        
    
    def __len__(self):
        return len(self.wav_list)
    

UNAL_zh_root_path = "/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Wenet_tts/WenetSpeech4TTS/Premium/"
class UNAL_zh_dataset(torch.utils.data.Dataset):
    
    def __init__(self, root_path=UNAL_zh_root_path):
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_seperate.model", self.normalizer)
        
        self.text_list = []
        self.wav_list = []
        
        for i in range(1, 10):
            sub_root_path = os.path.join(root_path, f"WenetSpeech4TTS_Premium_{i}")
            sub_txt_path = os.path.join(sub_root_path, "txts")
            sub_wav_path = os.path.join(sub_root_path, "wavs")
            
            for wav_file in os.listdir(sub_wav_path):
                wav_ab_path = os.path.join(sub_wav_path, wav_file)
                txt_ab_path = os.path.join(sub_txt_path, wav_file[:-4] + ".txt")
                
                self.text_list.append(txt_ab_path)
                self.wav_list.append(wav_ab_path)
    
    
    def __getitem__(self, index):
        audio_file = self.wav_list[index]
        text_file = self.text_list[index]
        
        wav, raw_mel, conditioning = process_prompt_audio(audio_file)
        with open(text_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
                
        if len(lines) >= 1:
            # 第一行包含文本内容，格式为: 文件名\t文本内容
            first_line = lines[0].strip()
            
            # 按制表符分割，取第二部分作为文本内容
            parts = first_line.split('\t')
            if len(parts) >= 2:
                text = parts[1].strip()

        
        text_tokens = custom_text_codes_generation(text)
        
        result = {
            "text": text_tokens,
            "wav": wav,
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
            "conditioning": conditioning.squeeze(0),
            "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
        }
        
        return result
    
    
    def __len__(self):
        return len(self.wav_list)
    
    

class UNAL_yue_dataset(torch.utils.data.Dataset):
    
    def __init__(self, 
        root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Canto_Youtube_dataset_processed",
        meta_file="Filtered_Results_with_paths.csv"
    ):
        self.root_path = root_path
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_seperate.model", self.normalizer)
        meta_file = os.path.join(root_path, meta_file)
        meata_df = pd.read_csv(meta_file)
        
        self.wav_list = meata_df["audio_file_path"].tolist()
        self.text_list = meata_df["text"].tolist()
        
        self.wav_list = [os.path.join(root_path, wav_path) for wav_path in self.wav_list]
        
        
        
    def __getitem__(self, index):
        audio_file = self.wav_list[index]
        text = self.text_list[index]
        
        wav, raw_mel, conditioning = process_prompt_audio(audio_file)
        norm_text = text_normalize(text)
        phones, w2p = g2p(norm_text)
        text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
        
        result = {
            "text": text_tokens,
            "wav": wav,
            # "audio": audio_tokens,
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
            "conditioning": conditioning.squeeze(0),
            "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "audio_file": audio_file,
        }
        
        return result
        
        
    
    def __len__(self):
        return len(self.wav_list)
    
    
    
class UNAL_yue_dataset_V2(torch.utils.data.Dataset):
    
    def __init__(self, 
        root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Canto_Youtube_dataset_processed",
        meta_file="Filtered_Results_with_audio_duration_and_split.csv"
    ):
        self.root_path = root_path
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_seperate.model", self.normalizer)
        meta_file = os.path.join(root_path, meta_file)
        meata_df = pd.read_csv(meta_file)
        
        meata_df = meata_df.drop_duplicates(subset=["audio_file_path", "text", "start", "end", "duration"])
        meata_df = meata_df.dropna()
        
        self.wav_list = meata_df["audio_file_path"].tolist()
        self.text_list = meata_df["text"].tolist()
        self.start_time_list = meata_df["start"].tolist()
        self.end_time_list = meata_df["end"].tolist()
        self.duration_list = meata_df["duration"].tolist()
        
        self.wav_list = [os.path.join(root_path, wav_path) for wav_path in self.wav_list]
        
        
        
    def __getitem__(self, index):
        try:
            audio_file = self.wav_list[index]
            text = self.text_list[index]
            start_time = self.start_time_list[index]
            end_time = self.end_time_list[index]
            
            wav, raw_mel, conditioning = process_prompt_audio(audio_file, start_time=start_time, end_time=end_time, use_crop=True)
            norm_text = text_normalize(text)
            phones, w2p = g2p(norm_text)
            text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
            
            result = {
                "text": text_tokens,
                "wav": wav,
                # "audio": audio_tokens,
                "raw_mel": raw_mel.squeeze(0),
                "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
                "conditioning": conditioning.squeeze(0),
                "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
                "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
                "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
                "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
                "audio_file": audio_file,
            }
            return result
        except Exception as e:
            print(f"Error processing {self.wav_list[index]}: {e}")
            return None
    


class UNAL_Special_dataset(torch.utils.data.Dataset):
    
    def __init__(
        self, 
        root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Special_Data_Pipeline/output/Final_special_data",
        meta_file="combined_verified_segments_final_cleaned_v2.csv",
        use_crop=True
    ):
        self.use_crop = use_crop
        self.root_path = root_path
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe.model", self.normalizer)
        
        self.text_list = []
        self.wav_list = []
        
        self.root_csv_path = os.path.join(root_path, meta_file)
        self.meta_df = pd.read_csv(self.root_csv_path)
    
    
    def __len__(self):
        return len(self.meta_df)


    def __getitem__(self, idx):
        similarity_score = torch.tensor([self.meta_df.iloc[idx]["pinyin_similarity"]])
        audio_file = self.meta_df.iloc[idx]["organized_file_path"]
        text = self.meta_df.iloc[idx]["Final_Merged"]
        audio_file = merge_paths(self.root_path, audio_file)
        wav, raw_mel, conditioning = process_prompt_audio(audio_file, use_crop=self.use_crop)
        text_tokens = custom_text_codes_generation(text, self.tokenizer)

        result = {
            "text": text_tokens,
            "wav": wav,
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
            "conditioning": conditioning.squeeze(0),
            "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "audio_file": audio_file,
            "similarity_score": similarity_score,
        }
        
        return result



class UNAL_Special_dataset_Compose(torch.utils.data.Dataset):
    def __init__(self, json_file, seed=91, usage="train"):
        self.json_file = json_file
        self.usage = usage
        
        with open(self.json_file, 'r') as f:
            self.data = json.load(f)
            
        self.base_dir = self.data["base_dir"]
        self.data = self.data['items']
        self.seed = seed
        self.melgenerator = MelSpectrogramFeatures()
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe.model", self.normalizer)
        
    def __len__(self):
        # TODO: TO BE IMPLEMENTED
        if self.usage == "train":
            return 8000
        else:
            return 20
    
    def __getitem__(self, index):
        if self.usage == "train":
            local_random = random.Random(self.seed + index)
        else:
            local_random = random.Random(self.seed + 91*index)
        
        
        speaker_idx = index % len(self.data)
        special_audio_list = self.data[speaker_idx]["special"]
        special_audio_list = [os.path.join(self.base_dir, audio_path) for audio_path in special_audio_list]
        special_text_list = self.data[speaker_idx]["special_whisper"]

        text_idx = local_random.randint(0, len(self.data[speaker_idx]["collector_whisper"]) - 1)
        custom_audio_list = self.data[speaker_idx]["collector_whisper"][text_idx]['segments']
        custom_audio_path = os.path.join(self.base_dir, self.data[speaker_idx]["collection"][text_idx])
        custom_audio_data, custom_audio_sr = torchaudio.load(custom_audio_path)
        if custom_audio_sr != 24000:
            custom_audio_data = torchaudio.transforms.Resample(custom_audio_sr, 24000)(custom_audio_data)
        
        # 从 special_text_list 选出 2-3 个，保持顺序
        num_special = local_random.randint(min(2, len(special_text_list) - 1), min(3, len(special_text_list) - 1))
        if len(special_text_list) >= num_special:
            start_special = local_random.randint(0, len(special_text_list) - num_special)
            selected_special = special_text_list[start_special:start_special + num_special]
        else:
            selected_special = special_text_list
        
        # 从 custom_audio_list 选出 3-4 个，保持顺序
        if len(custom_audio_list) >= 2:
            num_custom = local_random.randint(min(2, len(custom_audio_list) - 1), min(3, len(custom_audio_list) - 1))
            start_custom = local_random.randint(0, len(custom_audio_list) - num_custom)
            selected_custom = custom_audio_list[start_custom:start_custom + num_custom]
        else:
            selected_custom = custom_audio_list
        
        # 随机交叉拼接，保持各自内部顺序
        special_idx = 0
        custom_idx = 0
        
        merged_audio_data = []
        merged_special_audio_data = []
        merged_text_data = []
        
        # 创建位置标记列表，0表示special，1表示custom
        positions = [0] * len(selected_special) + [1] * len(selected_custom)
        local_random.shuffle(positions)
        
        # 按照随机位置顺序插入，保持各自内部顺序
        for pos in positions:
            if pos == 0:
                special_audio_path = os.path.join(self.base_dir, self.data[speaker_idx]['special'][special_idx])
                special_audio_data, special_audio_sr = torchaudio.load(special_audio_path)
                if special_audio_sr != 24000:
                    special_audio_data = torchaudio.transforms.Resample(special_audio_sr, 24000)(special_audio_data)
                merged_audio_data.append(special_audio_data)
                merged_text_data.append(selected_special[special_idx])
                merged_special_audio_data.append(special_audio_data)
                special_idx += 1
            else:
                start_time = int(selected_custom[custom_idx]['start'] * 24000)
                end_time = int(selected_custom[custom_idx]['end'] * 24000)
                current_custom_audio_data = custom_audio_data[:, start_time:end_time]
                merged_audio_data.append(current_custom_audio_data)
                merged_text_data.append(selected_custom[custom_idx]['text'])
                custom_idx += 1
        
        merged_audio_data = torch.cat(merged_audio_data, dim=1)
        merged_special_audio_data = torch.cat(merged_special_audio_data, dim=1)
        merged_text_data = '，'.join(merged_text_data)
        
        if merged_special_audio_data.shape[-1] > 24000*5 and local_random.random() < 0.9:   # 90% of the time, randomly crop a portion of the audio
            min_length = merged_special_audio_data.shape[-1] // 5
            max_length = int(merged_special_audio_data.shape[-1] * 3 / 5)
            random_length = local_random.randint(min_length, max_length + 1)
            
            max_start = merged_special_audio_data.shape[-1] - random_length
            random_start = local_random.randint(0, max_start + 1)
            
            audio_prompt = merged_special_audio_data[:, random_start:random_start+random_length]
        else:
            audio_prompt = merged_special_audio_data
            
        torchaudio.save("temp_merged_special_audio.wav", audio_prompt, 24000)
        torchaudio.save("temp_merged_audio.wav", merged_audio_data, 24000)
        
        cond_mel = self.melgenerator(audio_prompt).to(device)
        raw_mel = self.melgenerator(merged_audio_data).to(device)
        text_tokens = custom_text_codes_generation(merged_text_data, self.tokenizer)
        
        return {
            "text": text_tokens,
            "raw_text": merged_text_data,
            "raw_prompt_audio": audio_prompt,
            "wav": merged_audio_data,
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([merged_audio_data.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
        }


class UNAL_JP_dataset(torch.utils.data.Dataset):
    def __init__(self, 
        root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Japanese_Datasets/Tidy_v4", 
        meta_file="combined_metadata_cleaned_with_speaker_20251117_with_similarity_filtered.csv",
        use_crop=True
    ):
        self.root_path = root_path
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_ja.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        self.use_crop = use_crop
        
        meta_file = os.path.join(root_path, meta_file)
        self.meta_df = pd.read_csv(meta_file)
        self.meta_df = self.meta_df.dropna()
        self.meta_df = self.meta_df[self.meta_df["audio_length"] < 15]
        
        self.seed = 91


    def __len__(self):
        return len(self.meta_df)
    
    
    def __getitem__(self, index):
        local_random = random.Random(self.seed + index)
        try:
            text = self.meta_df.iloc[index]["transcript"]
            wav_path = os.path.join(self.root_path, self.meta_df.iloc[index]["new_path"])
            audio_data, audio_sr = torchaudio.load(wav_path)
            if audio_sr != 24000:
                audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
            audio_data = torch.mean(audio_data, dim=0, keepdim=True)
            if audio_data.shape[0] > 1:
                audio_data = audio_data[0].unsqueeze(0)
            duration = self.meta_df.iloc[index]["audio_length"]
            speaker = self.meta_df.iloc[index]["Speaker"]
            
            same_speaker_df = self.meta_df[self.meta_df["Speaker"] == speaker]
            same_speaker_length = len(same_speaker_df)
            
            if same_speaker_length > 10:
                complete_text_list = [text]
                complete_audio_list = [audio_data]
                # 10s 以内拼接一条数据
                additional_duration_1 = 0
                if duration < 10:
                    random_int_1 = local_random.randint(0, same_speaker_length - 1)
                    additional_text_1 = same_speaker_df.iloc[random_int_1]["transcript"]
                    additional_duration_1 = same_speaker_df.iloc[random_int_1]["audio_length"]
                    additional_audio_path_1 = os.path.join(self.root_path, same_speaker_df.iloc[random_int_1]["new_path"])
                    additional_audio_data_1, additional_audio_sr = torchaudio.load(additional_audio_path_1)
                    if additional_audio_sr != 24000:
                        additional_audio_data_1 = torchaudio.transforms.Resample(additional_audio_sr, 24000)(additional_audio_data_1)
                    additional_audio_data_1 = torch.mean(additional_audio_data_1, dim=0, keepdim=True)
                    if additional_audio_data_1.shape[0] > 1:
                        additional_audio_data_1 = additional_audio_data_1[0].unsqueeze(0)
                    complete_text_list.append(additional_text_1)
                    complete_audio_list.append(additional_audio_data_1)
                # 5s 以内拼接两条数据(额外拼接一条数据)
                if duration < 5 and (duration + additional_duration_1) < 10:
                    random_int_2 = local_random.randint(0, same_speaker_length - 1)
                    additional_text_2 = same_speaker_df.iloc[random_int_2]["transcript"]
                    additional_audio_path_2 = os.path.join(self.root_path, same_speaker_df.iloc[random_int_2]["new_path"])
                    additional_audio_data_2, additional_audio_sr = torchaudio.load(additional_audio_path_2)
                    additional_audio_data_2 = torchaudio.transforms.Resample(additional_audio_sr, 24000)(additional_audio_data_2) if additional_audio_sr != 24000 else additional_audio_data_2
                    additional_audio_data_2 = torch.mean(additional_audio_data_2, dim=0, keepdim=True)
                    additional_audio_data_2 = additional_audio_data_2[0].unsqueeze(0) if additional_audio_data_2.shape[0] > 1 else additional_audio_data_2
                    complete_text_list.append(additional_text_2)
                    complete_audio_list.append(additional_audio_data_2)
                
                # 拼接所有数据并且转成需要的格式
                merged_audio_data = torch.cat(complete_audio_list, dim=1)
                wav = merged_audio_data
                merged_text_data = '。'.join(complete_text_list)
                raw_mel = self.melgenerator(merged_audio_data).to(device)
                phones = g2p_ja(merged_text_data)
                phones = ["JP"+phone for phone in phones if phone in ja_symbols]
                text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
                    
                # 加载额外prompt
                random_int_prompt = local_random.randint(0, same_speaker_length - 1)
                prompt_text = same_speaker_df.iloc[random_int_prompt]["transcript"]
                prompt_audio_path = os.path.join(self.root_path, same_speaker_df.iloc[random_int_prompt]["new_path"])
                prompt_audio_data, prompt_audio_sr = torchaudio.load(prompt_audio_path)
                if prompt_audio_sr != 24000:
                    prompt_audio_data = torchaudio.transforms.Resample(prompt_audio_sr, 24000)(prompt_audio_data)
                prompt_audio_data = torch.mean(prompt_audio_data, dim=0, keepdim=True)
                if prompt_audio_data.shape[0] > 1:
                    prompt_audio_data = prompt_audio_data[0].unsqueeze(0)
                conditioning = self.melgenerator(prompt_audio_data).to(device)
                
                result = {
                    "text": text_tokens,
                    "wav": wav,
                    #
                    "conditioning": conditioning.squeeze(0),
                    "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
                    "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
                    "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
                    "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
                    "raw_mel": raw_mel.squeeze(0),
                    "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
                }
                return result
            
            # 如果speaker相关的数据量不足5条，直接老方法进行加载
            else:
                audio_file = os.path.join(self.root_path, wav_path)
                wav, raw_mel, conditioning = process_prompt_audio(audio_file, use_crop=self.use_crop)
                phones = g2p_ja(text)
                text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
                result = {
                    "text": text_tokens,
                    "wav": wav,
                    #
                    "conditioning": conditioning.squeeze(0),
                    "cond_lens": torch.tensor([conditioning.shape[-1]], dtype=torch.long),
                    "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
                    "wav_lengths": torch.tensor([wav.shape[-1]], dtype=torch.long),
                    "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
                    "raw_mel": raw_mel.squeeze(0),
                    "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
                }
                return result

        except Exception as e:
            print(f"Error processing {index}: {e}")
            import traceback
            traceback.print_exc()
            return None
        

class UNAL_JP_dataset_combined_dataset(torch.utils.data.Dataset):
    def __init__(self,
        root_path="/home/jovyan/work/huangbaixiang/Japanese_dataset/combined-japanese",
        meta_folder="data_meta",
        use_crop=True
    ):
        self.root_path = root_path
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_ja.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        self.use_crop = use_crop
        
        self.df = pl.read_parquet(os.path.join(root_path, meta_folder, "*.parquet"))
        self.df = self.df.filter(self.df['duration']>5)
        
        
    def __getitem__(self, index):
        audio_path = os.path.join(self.root_path, self.df[index]["wav_path"][0])
        duration = self.df[index]["duration"][0]
        text = self.df[index]["transcription"][0]

        audio_array, audio_sr = torchaudio.load(audio_path)
        audio = audio_array.mean(dim=0, keepdim=True)
        if audio_sr != 24000:
            audio = torchaudio.transforms.Resample(audio_sr, 24000)(audio)
        
        if self.use_crop:
            if audio.shape[-1] > 24000*5 and np.random.random() < 0.9:   # 90% of the time, randomly crop a portion of the audio
                min_length = audio.shape[-1]*2 // 5
                max_length = int(audio.shape[-1] * 3 / 5)
                random_length = np.random.randint(min_length, max_length + 1)
                
                max_start = audio.shape[-1] - random_length
                random_start = np.random.randint(0, max_start + 1)
                
                audio_prompt = audio[:, random_start:random_start+random_length]
            else:
                audio_prompt = audio
        else:
            audio_prompt = audio
            
        cond_mel = self.melgenerator(audio_prompt).to(device)
        raw_mel = self.melgenerator(audio).to(device)
        
        phones = g2p_ja(text)
        phones = ["JP"+phone for phone in phones if phone in ja_symbols]
        text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
        
        return {
            "text": text_tokens,
            "wav": audio,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }

    
    def __len__(self):
        return len(self.df)





class UNAL_JP_dataset_ASMR_archive(torch.utils.data.Dataset):
    def __init__(self,
        root_path="/home/jovyan/work/huangbaixiang/Japanese_dataset/ASMR-Archive-Processed",
        meta_folder="2022-08-meta",
        use_crop=True,
        use_nsfw=False
    ):
        self.root_path = root_path
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        self.tokenizer = TextTokenizer("checkpoints/bpe_ja.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        self.use_crop = use_crop
        
        self.df = pl.read_parquet(os.path.join(root_path, meta_folder, "*.parquet"))
        self.df = self.df.filter((self.df['duration']>5) & (self.df['duration']<20))
        
        if use_nsfw:
            self.df = self.df.filter(self.df['nsfw']==True)
        
    def __getitem__(self, index):
        audio_path = os.path.join(self.root_path, self.df[index]["wav_path"][0])
        text = self.df[index]["text"][0]
        audio, raw_mel, cond_mel = process_prompt_audio(audio_path)
        
        phones = g2p_ja(text)
        phones = ["JP"+phone for phone in phones if phone in ja_symbols]
        text_tokens = self.tokenizer.convert_tokens_to_ids(phones)
        
        return {
            "text": text_tokens,
            "wav": audio,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }
        
    def __len__(self):
        return len(self.df)


# 直接从原始的json里提取信息进行加载
# 声音未经过任何处理，这个时候训练出来的效果很差，甚至发不出来特殊token的声音
class UNAL_Special_dataset_HOHO(torch.utils.data.Dataset):
    def __init__(self,
        root_path = "/home/jovyan/work/huangbaixiang/xvideo",
        meta_file = "json_file_v0.json",
        use_crop = True,
        seed = 91
    ):
        self.root_path = root_path
        self.meta_file = meta_file
        self.normalizer = TextNormalizer()
        self.tokenizer = TextTokenizer("checkpoints/bpe_hoho.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        self.use_crop = use_crop
        
        with open(os.path.join(root_path, meta_file), 'r') as f:
            self.data = json.load(f)
        
        self.target_folder = os.path.join(self.root_path, f"{self.data['target']}_audio")
        usable_data = []
        vid_names = []
        lengths = []  # 存储每个数组的长度
        overall_length = 0
        for i in range(len(self.data["files"])):
            if len(self.data["files"][i]["data"]) <= 1:
                continue
            data_len = len(self.data["files"][i]["data"])
            usable_data.append(self.data["files"][i]['data'])
            lengths.append(data_len)
            vid_names.append(self.data["files"][i]["vid_name"])
            overall_length += data_len
        self.usable_data = usable_data
        self.vid_names = vid_names
        self.lengths = lengths  # 存储每个数组的长度
        self.overall_length = overall_length
        
        # 构建累积长度数组，用于快速查找
        self.cumulative_lengths = [0]
        for length in lengths:
            self.cumulative_lengths.append(self.cumulative_lengths[-1] + length)
        
        self.seed = seed
        self.global_index = 0
    
    def _find_array_index(self, global_idx):
        # 使用二分查找找到对应的数组索引
        import bisect
        array_idx = bisect.bisect_right(self.cumulative_lengths, global_idx) - 1
        local_idx = global_idx - self.cumulative_lengths[array_idx]
        return array_idx, local_idx
    
    def __getitem__(self, index):
        local_random = random.Random(self.seed + self.global_index)
        self.global_index += 1
        
        array_idx, local_idx = self._find_array_index(index)
        audio_path = os.path.join(self.target_folder, self.vid_names[array_idx]).replace(".mp4", ".wav")
        local_length = len(self.usable_data[array_idx])
        text_data = self.usable_data[array_idx][local_idx]["text"]
        start_time = self.usable_data[array_idx][local_idx]["start"]
        end_time = self.usable_data[array_idx][local_idx]["end"]
        if isinstance(start_time, str):
            start_time = int(start_time.split(":")[0]) * 60*60 + int(start_time.split(":")[1]) * 60 + \
                int(start_time.split(":")[2]) + float(int(start_time.split(":")[3])/30)
        if isinstance(end_time, str):
            end_time = int(end_time.split(":")[0]) * 60*60 + int(end_time.split(":")[1]) * 60 + \
                int(end_time.split(":")[2]) + float(int(end_time.split(":")[3])/30)
        
        audio_data, audio_sr = torchaudio.load(audio_path)
        if audio_sr != 24000:
            audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
        raw_audio_data = audio_data.mean(dim=0, keepdim=True)
        audio_data = raw_audio_data[:, int(start_time*24000):int(end_time*24000)]
        try:
            raw_mel = self.melgenerator(audio_data).to(device)
        except Exception as e:
            print(f"Error processing {index}: {e}")
            import traceback
            traceback.print_exc()
            import ipdb; ipdb.set_trace()
        text_tokens = self.tokenize_text(text_data)
        text_tokens = self.tokenizer.convert_tokens_to_ids(text_tokens)
        
        cond_idx = local_random.randint(0, local_length - 1)
        cond_start_time = self.usable_data[array_idx][cond_idx]["start"]
        cond_end_time = self.usable_data[array_idx][cond_idx]["end"]
        if isinstance(cond_start_time, str):
            cond_start_time = int(cond_start_time.split(":")[0]) * 60*60 + int(cond_start_time.split(":")[1]) * 60 + \
                int(cond_start_time.split(":")[2]) + float(int(cond_start_time.split(":")[3])/30)
        if isinstance(cond_end_time, str):
            cond_end_time = int(cond_end_time.split(":")[0]) * 60*60 + int(cond_end_time.split(":")[1]) * 60 + \
                int(cond_end_time.split(":")[2]) + float(int(cond_end_time.split(":")[3])/30)
        
        cond_audio_data = raw_audio_data[:, int(cond_start_time*24000):int(cond_end_time*24000)]
        cond_mel = self.melgenerator(cond_audio_data).to(device)
        
        return {
            "origin_text": text_data,
            "text": text_tokens,
            "wav": audio_data,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio_data.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }
    
    def __len__(self):
        return self.overall_length
    
    
    def tokenize_text(self, text):
        if not text:
            return []
        tokens = []
        # Pattern to match special tokens in angle brackets (e.g., <moan>, <hum>, <sorrow>)
        special_token_pattern = r'<[^>]+>'
        # Pattern to match Chinese characters (CJK Unified Ideographs)
        chinese_pattern = r'[\u4e00-\u9fff]'
        # Find all matches with their positions
        matches = []
        for match in re.finditer(special_token_pattern, text):
            matches.append((match.start(), match.end(), match.group(), 'special'))
        for match in re.finditer(chinese_pattern, text):
            matches.append((match.start(), match.end(), match.group(), 'chinese'))
        # Sort by position
        matches.sort(key=lambda x: x[0])
        # Extract tokens in order
        for start, end, token, token_type in matches:
            tokens.append(token)
        normalized_tokens = []
        for token in tokens:
            normalized_tokens.append("▁") # 这个不是下划线，是一个不知道什么符号
            normalized_tokens.append(token)
        return normalized_tokens


# 记载经过RMS对齐之后的声音
# 声音质量不一定更好但是音量什么的更稳定更合适
# 用的trasform，代表把list换成了dict用来加快检索
class UNAL_Special_dataset_HOHO_V2(torch.utils.data.Dataset):
    def __init__(self,
        root_path = "/home/jovyan/work/huangbaixiang/xvideo",
        meta_file = "json_file_v0_transformed.json",
        prompt_folder = None,
        use_crop = True,
        enable_concat_cond = False,
        seed = 91
    ):
        self.root_path = root_path
        self.meta_file = meta_file
        self.normalizer = TextNormalizer()
        self.tokenizer = TextTokenizer("checkpoints/bpe_hoho.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        self.use_crop = use_crop
        self.enable_concat_cond = enable_concat_cond
        
        with open(os.path.join(root_path, meta_file), 'r') as f:
            self.data = json.load(f)
        
        # 这里prompt folder决定了是否要采用
        self.prompt_folder = prompt_folder
        if self.prompt_folder is not None:
            self.prompt_folder = os.path.join(self.root_path, self.prompt_folder)
        
        # 1. 这里使用经过RMS对齐 并且 经过裁剪 之后的声音数据
        # 2. 这里的target目前暂时需要手动校准，确保他指向正确的文件夹(after normalize, segement, filtered)
        # #### 记住训练之前一定要手动check target是否指向的是正确的文件夹
        self.target_folder = os.path.join(self.root_path, self.data["target"])
        usable_data = {}
        vid_names = []
        lengths = []  # 存储每个数组的长度
        overall_length = 0
        for vid_num in list(self.data['files'].keys()):
            if len(self.data["files"][vid_num]["data"]) <= 1:
                continue
            data_len = len(self.data["files"][vid_num]["data"])
            usable_data[vid_num] = self.data["files"][vid_num]['data']
            lengths.append(data_len)
            overall_length += data_len
        self.usable_data = usable_data
        self.lengths = lengths  # 存储每个数组的长度
        self.overall_length = overall_length
        
        # 构建累积长度数组，用于快速查找
        self.cumulative_lengths = [0]
        for length in lengths:
            self.cumulative_lengths.append(self.cumulative_lengths[-1] + length)
        
        self.seed = seed
        self.global_index = 0
    
    def _find_array_index(self, global_idx):
        # 使用二分查找找到对应的数组索引
        import bisect
        array_idx = bisect.bisect_right(self.cumulative_lengths, global_idx) - 1
        local_idx = global_idx - self.cumulative_lengths[array_idx]
        return array_idx, local_idx
    
    def __getitem__(self, index):
        local_random = random.Random(self.seed + self.global_index)
        self.global_index += 1
        
        array_idx, local_idx = self._find_array_index(index)
        vid_num = list(self.usable_data.keys())[array_idx]
        audio_path = os.path.join(self.target_folder, f"{vid_num}_{local_idx}.wav")
        
        # local length 用来限定 condition index 的范围
        local_length = len(self.usable_data[vid_num])
        text_data = self.usable_data[vid_num][local_idx]["text"]
        audio_data, audio_sr = torchaudio.load(audio_path)
        if audio_sr != 24000:
            audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
        audio_data = audio_data.mean(dim=0, keepdim=True)
        try:
            raw_mel = self.melgenerator(audio_data).to(device)
        except Exception as e:
            print(f"Error processing {index}: {e}")
            import traceback
            traceback.print_exc()
            import ipdb; ipdb.set_trace()
        text_tokens = self.tokenize_text(text_data)
        text_tokens = self.tokenizer.convert_tokens_to_ids(text_tokens)
        
        # 如果没有prompt folder则默认去原始音频里采样一个cond
        if  self.prompt_folder is None:
            # 这里强制进行偏移，源于0112的实验结果，prompt与target对齐产生的结果效果好很多
            while True:
                cond_idx = local_random.randint(0, local_length - 1)
                if cond_idx != local_idx:
                    break
            cond_audio_path = os.path.join(self.target_folder, f"{vid_num}_{cond_idx}.wav")
            cond_audio_data, cond_audio_sr = torchaudio.load(cond_audio_path)
            if cond_audio_sr != 24000:
                cond_audio_data = torchaudio.transforms.Resample(cond_audio_sr, 24000)(cond_audio_data)
            cond_audio_data = cond_audio_data.mean(dim=0, keepdim=True)
            cond_mel = self.melgenerator(cond_audio_data).to(device)
        # 如果有prompt folder则从prompt folder里采样一个cond（排除local_idx对应的文件）
        else:
            # 找到所有以vid_num开头的文件
            pattern = os.path.join(self.prompt_folder, f"{vid_num}_*.wav")
            matching_files = glob(pattern)
            
            length_detector = 0
            concat_cond_audio_data = []
            while length_detector < 24000*3:
                
                cond_idx = local_random.randint(0, len(matching_files) - 1)
                cond_audio_path = matching_files[cond_idx]
                
                cond_audio_data, cond_audio_sr = torchaudio.load(cond_audio_path)
                if cond_audio_sr != 24000:
                    cond_audio_data = torchaudio.transforms.Resample(cond_audio_sr, 24000)(cond_audio_data)
                cond_audio_data = cond_audio_data.mean(dim=0, keepdim=True)
                concat_cond_audio_data.append(cond_audio_data)
                length_detector += cond_audio_data.shape[-1]
                if not self.enable_concat_cond:
                    break
                
            concat_cond_audio_data = torch.cat(concat_cond_audio_data, dim=-1)
            cond_mel = self.melgenerator(cond_audio_data).to(device)
        
        return {
            "origin_text": text_data,
            "text": text_tokens,
            "wav": audio_data,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio_data.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }
    
    def __len__(self):
        return self.overall_length
    
    
    def tokenize_text(self, text):
        if not text:
            return []
        tokens = []
        # Pattern to match special tokens in angle brackets (e.g., <moan>, <hum>, <sorrow>)
        special_token_pattern = r'<[^>]+>'
        # Pattern to match Chinese characters (CJK Unified Ideographs)
        chinese_pattern = r'[\u4e00-\u9fff]'
        # Find all matches with their positions
        matches = []
        for match in re.finditer(special_token_pattern, text):
            matches.append((match.start(), match.end(), match.group(), 'special'))
        for match in re.finditer(chinese_pattern, text):
            matches.append((match.start(), match.end(), match.group(), 'chinese'))
        # Sort by position
        matches.sort(key=lambda x: x[0])
        # Extract tokens in order
        for start, end, token, token_type in matches:
            tokens.append(token)
        normalized_tokens = []
        for token in tokens:
            normalized_tokens.append("▁") # 这个不是下划线，是一个不知道什么符号
            normalized_tokens.append(token)
        return normalized_tokens
    
    
class UNAL_MINNAN_dataset(torch.utils.data.Dataset):
    def __init__(self,
        root_path = "/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/MinSpeech/minspeech_full_adjust_audios",
        meta_file = "steve/detailed_audio_info_with_volume_check.csv",
        use_crop = True,
        seed = 91
    ):
        self.root_path = root_path
        self.meta_file = meta_file
        self.use_crop = use_crop
        self.seed = seed
        
        self.normalizer = TextNormalizer()
        self.tokenizer = TextTokenizer("checkpoints/bpe.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
    
        meta_file = os.path.join(root_path, meta_file)
        self.meta_df = pd.read_csv(meta_file)
        
        # 过滤掉声音太小的样本
        self.meta_df = self.meta_df[self.meta_df["rms_volume"] > 0.1]
        # 过滤掉声音持续时间太短的样本
        self.meta_df = self.meta_df[self.meta_df["audio_length"] > 1.0]
        # 过滤掉文本太长的样本
        self.meta_df = self.meta_df[self.meta_df["text_length"] < 60]
        
        
        
        
    def __len__(self):
        return len(self.meta_df)
    
    
    def __getitem__(self, index):
        audio_path = self.meta_df.iloc[index]["file_path"]
        text_data = self.meta_df.iloc[index]["text"]
        speaker_id = self.meta_df.iloc[index]["speaker_id"]
        text_data = self.tokenizer.tokenize(text_data)
        text_data = self.tokenizer.split_sentences(text_data, 120)[0]
        text_tokens = self.tokenizer.convert_tokens_to_ids(text_data)
        audio_path = os.path.join(self.root_path, audio_path)
        audio_data, audio_sr = torchaudio.load(audio_path)
        audio_data = audio_data.mean(dim=0, keepdim=True)
        if audio_sr != 24000:
            audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
        raw_mel = self.melgenerator(audio_data).to(device)
            
        local_speaker_df = self.meta_df[self.meta_df["speaker_id"] == speaker_id]
        local_random = random.Random(self.seed + index)
        cond_idx = local_random.randint(0, len(local_speaker_df) - 1)
        cond_audio_path = os.path.join(self.root_path, local_speaker_df.iloc[cond_idx]["file_path"])
        if cond_audio_path != audio_path:
            cond_audio_data, cond_audio_sr = torchaudio.load(cond_audio_path)
            if cond_audio_sr != 24000:
                cond_audio_data = torchaudio.transforms.Resample(cond_audio_sr, 24000)(cond_audio_data)
            cond_audio_data = cond_audio_data.mean(dim=0, keepdim=True)
            cond_mel = self.melgenerator(cond_audio_data).to(device)
        else:
            cond_mel = raw_mel
                
        return {
            "origin_text": text_data,
            "text": text_tokens,
            "wav": audio_data,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio_data.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }
    



class WeNet_Speech_ZH_dataset(torch.utils.data.Dataset):
    def __init__(self,
        root_path = "/home/jovyan/work/huangbaixiang/wenet-speech/Basic/WenetSpeech4TTS_Basic_0",
        use_crop = True,
        top_n = 100
    ):
        self.root_path = root_path
        self.top_n = top_n
        self.meta_file = f"top_{top_n}_selected_files.txt"
        self.use_crop = use_crop
        self.wav_folder = os.path.join(self.root_path, "wavs")
        self.txt_folder = os.path.join(self.root_path, "txts")
        self.normalizer = TextNormalizer()
        self.tokenizer = TextTokenizer("checkpoints/bpe_hoho.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        
        with open(os.path.join(self.root_path, self.meta_file), "r") as f:
            self.meta_df = f.read().splitlines()
        
    
    def __getitem__(self, index):
        
        meta_file = self.meta_df[index]
        wav_path = os.path.join(self.wav_folder, meta_file).replace(".txt", ".wav")
        txt_path = os.path.join(self.txt_folder, meta_file)
        audio_data, audio_sr = torchaudio.load(wav_path)
        with open(txt_path, "r") as f:
            content = f.read().splitlines()
            text = content[0].split("\t")[1]
        text_data = self.tokenizer.tokenize(text)
        text_data = self.tokenizer.split_sentences(text_data, 120)[0]
        text_tokens = self.tokenizer.convert_tokens_to_ids(text_data)
        
        audio_data, raw_mel, cond_mel = process_prompt_audio(wav_path)
        return {
            "origin_text": text_data,
            "text": text_tokens,
            "wav": audio_data,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio_data.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }


    
    def __len__(self):
        return self.top_n
    
    


class UNAL_Malaysia_dataset(torch.utils.data.Dataset):
    def __init__(self,
        root_path = "/home/jovyan/work/huangbaixiang/malaysia_data",
        meta_file = "meta_data.csv",
        use_crop = True,
        seed = 91
    ):
        from malaya_symbols import malaya_symbols
        self.root_path = root_path
        self.meta_file = meta_file
        self.use_crop = use_crop
        self.seed = seed
        
        self.meta_data = pd.read_csv(os.path.join(root_path, meta_file)).dropna()
        self.normalizer = TextNormalizer()
        self.tokenizer = TextTokenizer("checkpoints/bpe_malay.model", self.normalizer)
        self.melgenerator = MelSpectrogramFeatures()
        self.epi = epitran.Epitran("msa-Latn")
        self.special_char = '▁'
    
    def __len__(self):
        return len(self.meta_data)
    
    def __getitem__(self, index):
        audio_path = self.meta_data.iloc[index]["file_path"]
        text_data = self.meta_data.iloc[index]["text"]
        
        text_tokens = self.epi.trans_list(text_data)
        text_tokens = ["MA_"+token for token in text_tokens]
        # `text_tokens` is a list; replace space-token element-wise
        text_tokens = [self.special_char if t == "MA_ " else t for t in text_tokens]
        text_tokens = self.tokenizer.convert_tokens_to_ids(text_tokens)
        
        audio_data, audio_sr = torchaudio.load(audio_path)
        audio_data = audio_data.mean(dim=0, keepdim=True)
        if audio_sr != 24000:
            audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
        raw_mel = self.melgenerator(audio_data).to(device)

        local_random = random.Random(self.seed + index)
        if self.use_crop:
            if audio_data.shape[-1] > 24000 * 5 and local_random.random() < 0.9:
                min_length = audio_data.shape[-1] * 2 // 5
                max_length = int(audio_data.shape[-1] * 3 / 5)
                random_length = local_random.randint(min_length, max_length + 1)
                max_start = audio_data.shape[-1] - random_length
                random_start = local_random.randint(0, max_start + 1)
                audio_prompt = audio_data[:, random_start:random_start + random_length]
            else:
                audio_prompt = audio_data
        else:
            audio_prompt = audio_data

        cond_mel = self.melgenerator(audio_prompt).to(device)
        
        return {
            "origin_text": text_data,
            "text": text_tokens,
            "wav": audio_data,
            "conditioning": cond_mel.squeeze(0),
            "cond_lens": torch.tensor([cond_mel.shape[-1]], dtype=torch.long),
            "cond_idxs": torch.tensor([0], dtype=torch.long),  # Assuming single conditioning
            "wav_lengths": torch.tensor([audio_data.shape[-1]], dtype=torch.long),
            "text_lengths": torch.tensor([len(text_tokens)], dtype=torch.long),
            "raw_mel": raw_mel.squeeze(0),
            "raw_mel_lens": torch.tensor([raw_mel.shape[-1]], dtype=torch.long),
        }

    

def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    
    B = len(batch)        
    if B == 0:
        return None
    batch = {k: [dic[k] for dic in batch] for k in batch[0]}
    
    batch["wav_lengths"] = torch.stack(batch["wav_lengths"])
    batch["text_lengths"] = torch.stack(batch["text_lengths"])
    batch["raw_mel_lens"] = torch.stack(batch["raw_mel_lens"])
    batch['cond_lens'] = torch.stack(batch["cond_lens"])
    if "similarity_score" in batch.keys():
        batch["similarity_score"] = torch.stack(batch["similarity_score"])
    else:
        batch["similarity_score"] = torch.ones(B, 1)
    
    max_text_len = batch["text_lengths"].max()
    max_wav_len = batch["wav_lengths"].max()
    max_cond_len = batch["cond_lens"].max()
    max_raw_mel_len = batch["raw_mel_lens"].max()
    
    text_padded = torch.IntTensor(B, max_text_len)
    wav_padded = torch.FloatTensor(B, 1, max_wav_len)
    cond_padded = torch.FloatTensor(B, 100, max_cond_len)
    raw_mel_padded = torch.FloatTensor(B, 100, max_raw_mel_len)
    
    text_padded = text_padded.zero_()
    wav_padded = wav_padded.zero_()
    cond_padded = cond_padded.zero_()
    raw_mel_padded = raw_mel_padded.zero_()
    
    for i in range(B):
        text = batch["text"][i]
        text_padded[i, : batch["text_lengths"][i]] = torch.IntTensor(text)
        wav = batch["wav"][i]
        wav_padded[i, :, : batch["wav_lengths"][i]] = torch.FloatTensor(wav)
        cond = batch["conditioning"][i]
        cond_padded[i, :, : batch["cond_lens"][i]] = torch.FloatTensor(cond.cpu())
        raw_mel = batch["raw_mel"][i]
        raw_mel_padded[i, :, : batch["raw_mel_lens"][i]] = torch.FloatTensor(raw_mel.cpu())

    batch["wav"] = wav_padded
    batch["text"] = text_padded
    batch['conditioning'] = cond_padded
    batch['raw_mel'] = raw_mel_padded
    
    return batch







if __name__ == "__main__":
    dataset = UNAL_Malaysia_dataset(
        root_path = "/home/jovyan/work/huangbaixiang/malaysia_data",
        meta_file = "meta_data.csv",
        use_crop = True,
        seed = 91
    )
    print("Dataset length: ", len(dataset))
    x = dataset[0]





# if __name__ == "__main__":
#     dataset = WeNet_Speech_ZH_dataset(
#         use_crop = True,
#         top_n = 100
#     )
#     print("Dataset length: ", len(dataset))
#     x = dataset[0]
#     import ipdb; ipdb.set_trace()




# if __name__ == "__main__":
#     dataset = UNAL_MINNAN_dataset(
#         root_path = "/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/MinSpeech/minspeech_full_adjust_audios",
#         meta_file = "steve/detailed_audio_info_with_volume_check.csv",
#         use_crop = True,
#         seed = 91
#     )
#     print("Dataset length: ", len(dataset))
#     x = dataset[0]
#     import ipdb; ipdb.set_trace()




# if __name__ == "__main__":
#     dataset = UNAL_Special_dataset_HOHO_V2(
#         root_path="/home/jovyan/work/huangbaixiang/xvideo",
#         # meta_file="json_file_v1_0206_transformed_filtered.json",
#         # prompt_folder = "prompt_seg_v1_0206",
        
#         meta_file="json_file_v1_0304_transformed_filtered.json",
#         prompt_folder = "prompt_seg_v1_0304",
#         use_crop=True,
#         enable_concat_cond=True
#     )
#     print("Dataset length: ", len(dataset))
#     for idx, item in enumerate(dataset):
#         print(idx)
#     import ipdb; ipdb.set_trace()


# if __name__ == "__main__":
#     dataset = UNAL_JP_dataset_ASMR_archive(
#         root_path="/home/jovyan/work/huangbaixiang/Japanese_dataset/ASMR-Archive-Processed",
#         meta_folder="2022-08-meta",
#         use_crop=True
#     )
#     print("Dataset length: ", len(dataset))
#     x = dataset[0]
#     import ipdb; ipdb.set_trace()





# if __name__ == "__main__":
#     dataset = UNAL_JP_dataset(
#         root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Japanese_Datasets/Tidy_v4",
#         meta_file="combined_metadata_cleaned_with_speaker_20251117_with_similarity_filtered.csv",
#         use_crop=True
#     )
#     print("Dataset length: ", len(dataset))
#     x = dataset[0]
#     import ipdb; ipdb.set_trace()
#     subdataset = Subset(dataset, range(17949*4, 17949*4+4))
#     data_loader = torch.utils.data.DataLoader(
#         dataset, batch_size=4, collate_fn=collate_fn, shuffle=False,
#     )
#     for i, batch in tqdm(enumerate(data_loader), total=len(data_loader)):
#         import ipdb; ipdb.set_trace()        




# if __name__ == "__main__":
#     dataset = UNAL_Special_dataset_Compose(
#         json_file="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/"
#         "Special_Data_Pipeline/output/Final_special_data/high_tone_music_sound/finder_with_transcripts.json"
#     )
#     print("Dataset length: ", len(dataset))
#     x = dataset[0]
#     import ipdb;ipdb.set_trace()



# if __name__ == "__main__":
#     batch_size = 4
#     dataset = UNAL_Special_dataset(
#         root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Special_Data_Pipeline/output/Final_special_data",
#         meta_file="hbx/audio_length520_with_scores.csv",
#         use_crop=True
#     )
    
#     data_loader = torch.utils.data.DataLoader(
#         dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False,
#     )
    
#     data = next(iter(data_loader))
    
#     import ipdb
#     ipdb.set_trace()
    
    
    # dataset = zoeng_indextts_dataset()
    # # dataset = UNAL_yue_dataset()
    # print("Dataset length: ", len(dataset))

    
    # print(dataset[0])
        
    # import ipdb
    # ipdb.set_trace()
    
    # data_loader = torch.utils.data.DataLoader(
    #     dataset, batch_size=4, collate_fn=collate_fn
    # )
    
    # for batch in data_loader:
    #     print("Batch: ", batch)
    #     import ipdb
    #     ipdb.set_trace()
        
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
    
    