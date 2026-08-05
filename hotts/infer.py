import os
import sys
import time
from subprocess import CalledProcessError
from typing import Dict, List

import numpy as np
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from omegaconf import OmegaConf
from tqdm import tqdm

import warnings

from hotts.vqvae.xtts_dvae import DiscreteVAE
from trainer.cantonese import g2p, text_normalize
from trainer.japanese_processor import g2p as g2p_ja

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from hotts.BigVGAN.models import BigVGAN as Generator
from hotts.gpt.model import UnifiedVoice
from hotts.utils.checkpoint import load_checkpoint
from hotts.utils.feature_extractors import MelSpectrogramFeatures

from hotts.utils.front import TextNormalizer, TextTokenizer

import logging
logging.getLogger("WeTextProcessing").setLevel(logging.WARNING)


def load_audio(path: str):
    """Load audio as (waveform [C, T], sample_rate) via soundfile.

    Newer torchaudio.load()/save() require torchcodec (+ CUDA 13 libs); avoid that path.
    """
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), int(sr)


def save_audio(path: str, wav: torch.Tensor, sample_rate: int):
    """Save waveform [C, T] or [T] to wav via soundfile."""
    import soundfile as sf
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu()
        if wav.dtype == torch.int16:
            wav = wav.float() / 32768.0
        else:
            wav = wav.float()
            max_abs = wav.abs().max()
            if max_abs > 1.0:
                wav = wav / max_abs
        arr = wav.numpy()
    else:
        arr = wav
    if arr.ndim == 2:
        arr = arr.T  # soundfile wants [T, C]
    sf.write(path, arr, sample_rate)


class HOTTS:
    def __init__(
        self, cfg_path="checkpoints/config.yaml", model_dir="checkpoints", gpt_ckpt="checkpoints/gpt.pth", is_fp16=True, device=None, use_cuda_kernel=None,
    ):
        """
        Args:
            cfg_path (str): path to the config file.
            model_dir (str): path to the model directory.
            is_fp16 (bool): whether to use fp16.
            device (str): device to use (e.g., 'cuda:0', 'cpu'). If None, it will be set automatically based on the availability of CUDA or MPS.
            use_cuda_kernel (None | bool): whether to use BigVGan custom fused activation CUDA kernel, only for CUDA device.
        """
        if device is not None:
            self.device = device
            self.is_fp16 = False if device == "cpu" else is_fp16
            self.use_cuda_kernel = use_cuda_kernel is not None and use_cuda_kernel and device.startswith("cuda")
        elif torch.cuda.is_available():
            self.device = "cuda:0"
            self.is_fp16 = is_fp16
            self.use_cuda_kernel = use_cuda_kernel is None or use_cuda_kernel
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            self.is_fp16 = False # Use float16 on MPS is overhead than float32
            self.use_cuda_kernel = False
        else:
            self.device = "cpu"
            self.is_fp16 = False
            self.use_cuda_kernel = False
            print(">> Be patient, it may take a while to run in CPU mode.")

        self.cfg = OmegaConf.load(cfg_path)
        self.model_dir = model_dir
        self.dtype = torch.float16 if self.is_fp16 else None
        self.stop_mel_token = self.cfg.gpt.stop_mel_token

        # Comment-off to load the VQ-VAE model for debugging tokenizer
        #   https://github.com/index-tts/index-tts/issues/34
        #
        # from hotts.vqvae.xtts_dvae import DiscreteVAE
        self.dvae = DiscreteVAE(**self.cfg.vqvae)
        self.dvae_path = os.path.join(self.model_dir, self.cfg.dvae_checkpoint)
        load_checkpoint(self.dvae, self.dvae_path)
        self.dvae = self.dvae.to(self.device)
        if self.is_fp16:
            self.dvae.eval().half()
        else:
            self.dvae.eval()
        print(">> vqvae weights restored from:", self.dvae_path)
        self.gpt = UnifiedVoice(**self.cfg.gpt)
        # self.gpt_path = os.path.join(self.model_dir, self.cfg.gpt_checkpoint)
        self.gpt_path = gpt_ckpt
        load_checkpoint(self.gpt, self.gpt_path)
        
        # ### 替换old model的conditioning_encoder
        # old_cfg = OmegaConf.load("checkpoints/config.yaml")
        # self.old_gpt = UnifiedVoice(**old_cfg.gpt)
        # self.old_gpt_path = "checkpoints/gpt.pth"
        # load_checkpoint(self.old_gpt, self.old_gpt_path)
        # self.gpt.perceiver_encoder = self.old_gpt.perceiver_encoder
        # self.gpt.conditioning_encoder = self.old_gpt.conditioning_encoder
        # ### 替换old model的conditioning_encoder
        
        
        
        self.gpt = self.gpt.to(self.device)
        if self.is_fp16:
            self.gpt.eval().half()
        else:
            self.gpt.eval()
        print(">> GPT weights restored from:", self.gpt_path)
        if self.is_fp16:
            try:
                import deepspeed
                print("using deepspeed for inference here: ")
                use_deepspeed = True
            except (ImportError, OSError, CalledProcessError) as e:
                use_deepspeed = False
                print(f">> DeepSpeed加载失败，回退到标准推理: {e}")
                print("See more details https://www.deepspeed.ai/tutorials/advanced-install/")

            print("disable using kv_cache here")
            self.gpt.post_init_gpt2_config(use_deepspeed=use_deepspeed, kv_cache=False, half=True)
        else:
            self.gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=True, half=False)

        if self.use_cuda_kernel:
            # preload the CUDA kernel for BigVGAN
            try:
                from hotts.BigVGAN.alias_free_activation.cuda import load as anti_alias_activation_loader
                anti_alias_activation_cuda = anti_alias_activation_loader.load()
                print(">> Preload custom CUDA kernel for BigVGAN", anti_alias_activation_cuda)
            except Exception as e:
                print(">> Failed to load custom CUDA kernel for BigVGAN. Falling back to torch.", e, file=sys.stderr)
                print(" Reinstall with `pip install -e . --no-deps --no-build-isolation` to prebuild `anti_alias_activation_cuda` kernel.", file=sys.stderr)
                print(
                    "See more details: https://github.com/index-tts/index-tts/issues/164#issuecomment-2903453206", file=sys.stderr
                )
                self.use_cuda_kernel = False
        self.bigvgan = Generator(self.cfg.bigvgan, use_cuda_kernel=self.use_cuda_kernel)
        self.bigvgan_path = os.path.join(self.model_dir, self.cfg.bigvgan_checkpoint)
        vocoder_dict = torch.load(self.bigvgan_path, map_location="cpu")
        self.bigvgan.load_state_dict(vocoder_dict["generator"])
        self.bigvgan = self.bigvgan.to(self.device)
        # remove weight norm on eval mode
        self.bigvgan.remove_weight_norm()
        self.bigvgan.eval()
        print(">> bigvgan weights restored from:", self.bigvgan_path)
        self.bpe_path = os.path.join(self.model_dir, self.cfg.dataset["bpe_model"])
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        print(">> TextNormalizer loaded")
        self.tokenizer = TextTokenizer(self.bpe_path, self.normalizer)
        print(">> bpe model loaded from:", self.bpe_path)
        # 缓存参考音频mel：
        self.cache_audio_prompt = None
        self.cache_cond_mel = None
        # 进度引用显示（可选）
        self.gr_progress = None
        self.model_version = self.cfg.version if hasattr(self.cfg, "version") else None

    def remove_long_silence(self, codes: torch.Tensor, silent_token=52, max_consecutive=30):
        """
        Shrink special tokens (silent_token and stop_mel_token) in codes
        codes: [B, T]
        """
        code_lens = []
        codes_list = []
        device = codes.device
        dtype = codes.dtype
        isfix = False
        for i in range(0, codes.shape[0]):
            code = codes[i]
            if not torch.any(code == self.stop_mel_token).item():
                len_ = code.size(0)
            else:
                stop_mel_idx = (code == self.stop_mel_token).nonzero(as_tuple=False)
                len_ = stop_mel_idx[0].item() if len(stop_mel_idx) > 0 else code.size(0)

            count = torch.sum(code == silent_token).item()
            if count > max_consecutive:
                # code = code.cpu().tolist()
                ncode_idx = []
                n = 0
                for k in range(len_):
                    assert code[k] != self.stop_mel_token, f"stop_mel_token {self.stop_mel_token} should be shrinked here"
                    if code[k] != silent_token:
                        ncode_idx.append(k)
                        n = 0
                    elif code[k] == silent_token and n < 10:
                        ncode_idx.append(k)
                        n += 1
                    # if (k == 0 and code[k] == 52) or (code[k] == 52 and code[k-1] == 52):
                    #    n += 1
                # new code
                len_ = len(ncode_idx)
                codes_list.append(code[ncode_idx])
                isfix = True
            else:
                # shrink to len_
                codes_list.append(code[:len_])
            code_lens.append(len_)
        if isfix:
            if len(codes_list) > 1:
                codes = pad_sequence(codes_list, batch_first=True, padding_value=self.stop_mel_token)
            else:
                codes = codes_list[0].unsqueeze(0)
        else:
            # unchanged
            pass
        # clip codes to max length
        max_len = max(code_lens)
        if max_len < codes.shape[1]:
            codes = codes[:, :max_len]
        code_lens = torch.tensor(code_lens, dtype=torch.long, device=device)
        return codes, code_lens

    def bucket_sentences(self, sentences, bucket_max_size=4) -> List[List[Dict]]:
        """
        Sentence data bucketing.
        if ``bucket_max_size=1``, return all sentences in one bucket.
        """
        outputs: List[Dict] = []
        for idx, sent in enumerate(sentences):
            outputs.append({"idx": idx, "sent": sent, "len": len(sent)})
       
        if len(outputs) > bucket_max_size:
            # split sentences into buckets by sentence length
            buckets: List[List[Dict]] = []
            factor = 1.5
            last_bucket = None
            last_bucket_sent_len_median = 0

            for sent in sorted(outputs, key=lambda x: x["len"]):
                current_sent_len = sent["len"]
                if current_sent_len == 0:
                    print(">> skip empty sentence")
                    continue
                if last_bucket is None \
                        or current_sent_len >= int(last_bucket_sent_len_median * factor) \
                        or len(last_bucket) >= bucket_max_size:
                    # new bucket
                    buckets.append([sent])
                    last_bucket = buckets[-1]
                    last_bucket_sent_len_median = current_sent_len
                else:
                    # current bucket can hold more sentences
                    last_bucket.append(sent) # sorted
                    mid = len(last_bucket) // 2
                    last_bucket_sent_len_median = last_bucket[mid]["len"]
            last_bucket=None
            # merge all buckets with size 1
            out_buckets: List[List[Dict]] = []
            only_ones: List[Dict] = []
            for b in buckets:
                if len(b) == 1:
                    only_ones.append(b[0])
                else:
                    out_buckets.append(b)
            if len(only_ones) > 0:
                # merge into previous buckets if possible
                # print("only_ones:", [(o["idx"], o["len"]) for o in only_ones])
                for i in range(len(out_buckets)):
                    b = out_buckets[i]
                    if len(b) < bucket_max_size:
                        b.append(only_ones.pop(0))
                        if len(only_ones) == 0:
                            break
                # combined all remaining sized 1 buckets
                if len(only_ones) > 0:
                    out_buckets.extend([only_ones[i:i+bucket_max_size] for i in range(0, len(only_ones), bucket_max_size)])
            return out_buckets
        return [outputs]

    def pad_tokens_cat(self, tokens: List[torch.Tensor]) -> torch.Tensor:
        if self.model_version and self.model_version >= 1.5:
            # 1.5版本以上，直接使用stop_text_token 右侧填充，填充到最大长度
            # [1, N] -> [N,]
            tokens = [t.squeeze(0) for t in tokens]
            return pad_sequence(tokens, batch_first=True, padding_value=self.cfg.gpt.stop_text_token, padding_side="right")
        max_len = max(t.size(1) for t in tokens)
        outputs = []
        for tensor in tokens:
            pad_len = max_len - tensor.size(1)
            if pad_len > 0:
                n = min(8, pad_len)
                tensor = torch.nn.functional.pad(tensor, (0, n), value=self.cfg.gpt.stop_text_token)
                tensor = torch.nn.functional.pad(tensor, (0, pad_len - n), value=self.cfg.gpt.start_text_token)
            tensor = tensor[:, :max_len]
            outputs.append(tensor)
        tokens = torch.cat(outputs, dim=0)
        return tokens

    def pad_mel_spectrograms(self, mel_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Pad mel spectrograms to the same length for batch processing.
        
        Args:
            mel_list: List of mel spectrograms with shape [1, mel_dim, time_steps]
            
        Returns:
            Padded mel spectrograms with shape [batch_size, mel_dim, max_time_steps]
        """
        if len(mel_list) == 1:
            return mel_list[0]
        
        # Find the maximum time dimension
        max_time_steps = max(mel.shape[-1] for mel in mel_list)
        
        # Pad each mel spectrogram to the maximum length
        padded_mels = []
        for mel in mel_list:
            current_time_steps = mel.shape[-1]
            if current_time_steps < max_time_steps:
                # Pad with zeros on the time dimension (right side)
                pad_length = max_time_steps - current_time_steps
                padded_mel = torch.nn.functional.pad(mel, (0, pad_length), mode='constant', value=0.0)
            else:
                padded_mel = mel
            padded_mels.append(padded_mel)
        
        print("padded_mels.shape: ", torch.cat(padded_mels, dim=0).shape)
        # Concatenate along batch dimension
        return torch.cat(padded_mels, dim=0)

    def compute_code_lens_from_stop_token(self, batch_codes: torch.Tensor) -> torch.Tensor:
        """
        Compute code lengths based on stop token positions in batch_codes.
        
        Args:
            batch_codes: Tensor with shape [batch_size, seq_len] containing mel codes
            
        Returns:
            Tensor with shape [batch_size] containing the length of each sequence up to stop token
        """
        batch_size = batch_codes.shape[0]
        code_lens = []
        
        for i in range(batch_size):
            # Find the first occurrence of stop_mel_token in this sequence
            stop_indices = (batch_codes[i] == self.stop_mel_token).nonzero(as_tuple=True)[0]
            
            if len(stop_indices) > 0:
                # If stop token is found, use its position as the length
                code_len = stop_indices[0].item()
            else:
                # If no stop token is found, use the full sequence length
                code_len = batch_codes.shape[1]
            
            code_lens.append(code_len)
        
        return torch.tensor(code_lens, device=batch_codes.device, dtype=torch.long)

    def torch_empty_cache(self):
        try:
            if "cuda" in str(self.device):
                torch.cuda.empty_cache()
            elif "mps" in str(self.device):
                torch.mps.empty_cache()
        except Exception as e:
            pass

    def _set_gr_progress(self, value, desc):
        if self.gr_progress is not None:
            self.gr_progress(value, desc=desc)

    # 快速推理：对于“多句长文本”，可实现至少 2~10 倍以上的速度提升~ （First modified by sunnyboxs 2025-04-16）
    def infer_fast(self, audio_prompt_list, text_list, output_path, verbose=False, max_text_tokens_per_sentence=100, sentences_bucket_max_size=4, **generation_kwargs):
        """
        Args:
            ``max_text_tokens_per_sentence``: 分句的最大token数，默认``100``，可以根据GPU硬件情况调整
                - 越小，batch 越多，推理速度越*快*，占用内存更多，可能影响质量
                - 越大，batch 越少，推理速度越*慢*，占用内存和质量更接近于非快速推理
            ``sentences_bucket_max_size``: 分句分桶的最大容量，默认``4``，可以根据GPU内存调整
                - 越大，bucket数量越少，batch越多，推理速度越*快*，占用内存更多，可能影响质量
                - 越小，bucket数量越多，batch越少，推理速度越*慢*，占用内存和质量更接近于非快速推理
        """
        print(">> start fast inference...")
        
        self._set_gr_progress(0, "start fast inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        cond_mel_list = []
        cond_mel_lens = []
        for audio_prompt in audio_prompt_list:  
            # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
            if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
                audio, sr = load_audio(audio_prompt)
                audio = torch.mean(audio, dim=0, keepdim=True)
                if audio.shape[0] > 1:
                    audio = audio[0].unsqueeze(0)
                audio = torchaudio.transforms.Resample(sr, 24000)(audio)
                cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
                cond_mel_frame = cond_mel.shape[-1]
                if verbose:
                    print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

                self.cache_audio_prompt = audio_prompt
                self.cache_cond_mel = cond_mel
            else:
                cond_mel = self.cache_cond_mel
                cond_mel_frame = cond_mel.shape[-1]
                pass
            cond_mel_list.append(cond_mel)
            cond_mel_lens.append(cond_mel_frame)
            
        cond_mel = self.pad_mel_spectrograms(cond_mel_list)
        auto_conditioning = cond_mel
        cond_mel_lengths = torch.tensor(cond_mel_lens, device=self.device)

        # text_tokens
        text_tokens_list = []
        for text in text_list:
            text_tokens_list.append(self.tokenizer.tokenize(text))
        
        # sentences = self.tokenizer.split_sentences(text_tokens_list, max_tokens_per_sentence=max_text_tokens_per_sentence)
        sentences = text_tokens_list
        
        # import ipdb; ipdb.set_trace()
        
        if verbose:
            print(">> text token count:", len(text_tokens_list))
            print("   splited sentences count:", len(sentences))
            print("   max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0

        # text processing
        all_text_tokens: List[List[torch.Tensor]] = []
        self._set_gr_progress(0.1, "text processing...")
        bucket_max_size = sentences_bucket_max_size if self.device != "cpu" else 1
        all_sentences = self.bucket_sentences(sentences, bucket_max_size=bucket_max_size)
        bucket_count = len(all_sentences)
        if verbose:
            print(">> sentences bucket_count:", bucket_count,
                  "bucket sizes:", [(len(s), [t["idx"] for t in s]) for s in all_sentences],
                  "bucket_max_size:", bucket_max_size)
        for sentences in all_sentences:
            temp_tokens: List[torch.Tensor] = []
            all_text_tokens.append(temp_tokens)
            for item in sentences:
                sent = item["sent"]
                text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
                text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
                if verbose:
                    print(text_tokens)
                    print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                    # debug tokenizer
                    text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                    print("text_token_syms is same as sentence tokens", text_token_syms == sent) 
                temp_tokens.append(text_tokens)
        
            
        # Sequential processing of bucketing data
        all_batch_num = sum(len(s) for s in all_sentences)
        all_batch_codes = []
        processed_num = 0
        for item_tokens in all_text_tokens:
            batch_num = len(item_tokens)
            if batch_num > 1:
                batch_text_tokens = self.pad_tokens_cat(item_tokens)
            else:
                batch_text_tokens = item_tokens[0]
            processed_num += batch_num
            # gpt speech
            self._set_gr_progress(0.2 + 0.3 * processed_num/all_batch_num, f"gpt inference speech... {processed_num}/{all_batch_num}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(batch_text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    temp_codes = self.gpt.inference_speech(auto_conditioning, batch_text_tokens,
                                        cond_mel_lengths=cond_mel_lengths,
                                        # text_lengths=text_len,
                                        do_sample=do_sample,
                                        top_p=top_p,
                                        top_k=top_k,
                                        temperature=temperature,
                                        num_return_sequences=autoregressive_batch_size,
                                        length_penalty=length_penalty,
                                        num_beams=num_beams,
                                        repetition_penalty=repetition_penalty,
                                        max_generate_length=max_mel_tokens,
                                        **generation_kwargs)
                    all_batch_codes.append(temp_codes)
            gpt_gen_time += time.perf_counter() - m_start_time

        # gpt latent
        self._set_gr_progress(0.5, "gpt inference latents...")
        all_idxs = []
        all_latents = []
        has_warned = False
        for batch_codes, batch_tokens, batch_sentences in zip(all_batch_codes, all_text_tokens, all_sentences):
            for i in range(batch_codes.shape[0]):
                codes = batch_codes[i]  # [x]
                if not has_warned and codes[-1] != self.stop_mel_token:
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding `max_mel_tokens` ({max_mel_tokens}). "
                        f"Consider reducing `max_text_tokens_per_sentence`({max_text_tokens_per_sentence}) or increasing `max_mel_tokens`.",
                        category=RuntimeWarning
                    )
                    has_warned = True
                codes = codes.unsqueeze(0)  # [x] -> [1, x]
                if verbose:
                    print("codes:", codes.shape)
                    print(codes)
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                if verbose:
                    print("fix codes:", codes.shape)
                    print(codes)
                    print("code_lens:", code_lens)
                text_tokens = batch_tokens[i]
                all_idxs.append(batch_sentences[i]["idx"])
                m_start_time = time.perf_counter()
                with torch.no_grad():
                    with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                        latent = \
                            self.gpt(auto_conditioning[i].unsqueeze(0), text_tokens,
                                        torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                                        code_lens*self.gpt.mel_length_compression,
                                        cond_mel_lengths=cond_mel_lengths[i].unsqueeze(0),
                                        return_latent=True, clip_inputs=False)
                        gpt_forward_time += time.perf_counter() - m_start_time
                        all_latents.append(latent)
        del all_batch_codes, all_text_tokens, all_sentences
        # bigvgan chunk
        chunk_size = 2
        all_latents = [all_latents[all_idxs.index(i)] for i in range(len(all_latents))]
        if verbose:
            print(">> all_latents:", len(all_latents))
            print("  latents length:", [l.shape[1] for l in all_latents])
        chunk_latents = [all_latents[i : i + chunk_size] for i in range(0, len(all_latents), chunk_size)]
        chunk_length = len(chunk_latents)
        latent_length = len(all_latents)

        # bigvgan chunk decode
        self._set_gr_progress(0.7, "bigvgan decode...")
        tqdm_progress = tqdm(total=latent_length, desc="bigvgan")
        for items in chunk_latents:
            tqdm_progress.update(len(items))
            latent = torch.cat(items, dim=1)
            with torch.no_grad():
                with torch.amp.autocast(latent.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    m_start_time = time.perf_counter()
                    wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)
                    pass
            wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
            wavs.append(wav.cpu()) # to cpu before saving

        # clear cache
        tqdm_progress.close()  # 确保进度条被关闭
        del all_latents, chunk_latents
        end_time = time.perf_counter()
        self.torch_empty_cache()

        # wav audio output
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> Reference audio length: {cond_mel_frame * 256 / sampling_rate:.2f} seconds")
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total fast inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> [fast] bigvgan chunk_length: {chunk_length}")
        print(f">> [fast] batch_num: {all_batch_num} bucket_max_size: {bucket_max_size}", f"bucket_count: {bucket_count}" if bucket_max_size > 1 else "")
        print(f">> [fast] RTF: {(end_time - start_time) / wav_length:.4f}")

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            # os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)
            return output_path
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)

    # 原始推理模式
    def infer(self, audio_prompt, text, output_path, verbose=False, max_text_tokens_per_sentence=300,lang=None, **generation_kwargs):
        print(">> start inference...")
        self._set_gr_progress(0, "start inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        if isinstance(audio_prompt, str):
            # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
            if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
                audio, sr = load_audio(audio_prompt)
                audio = torch.mean(audio, dim=0, keepdim=True)
                if audio.shape[0] > 1:
                    audio = audio[0].unsqueeze(0)
                audio = torchaudio.transforms.Resample(sr, 24000)(audio)
                cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
                cond_mel_frame = cond_mel.shape[-1]
                if verbose:
                    print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

                self.cache_audio_prompt = audio_prompt
                self.cache_cond_mel = cond_mel
            else:
                cond_mel = self.cache_cond_mel
                cond_mel_frame = cond_mel.shape[-1]
                pass
        else:
            cond_mel = audio_prompt
            cond_mel_frame = cond_mel.shape[-1]

        self._set_gr_progress(0.1, "text processing...")
        auto_conditioning = cond_mel
        text_tokens_list = self.tokenizer.tokenize(text)
        sentences = self.tokenizer.split_sentences(text_tokens_list, max_text_tokens_per_sentence)
        if verbose:
            print("text token count:", len(text_tokens_list))
            print("sentences count:", len(sentences))
            print("max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0
        progress = 0
        has_warned = False
        for sent in sentences:
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            # text_tokens = F.pad(text_tokens, (0, 1), value=1)
            if verbose:
                print(text_tokens)
                print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                # debug tokenizer
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print("text_token_syms is same as sentence tokens", text_token_syms == sent)

            # text_len = torch.IntTensor([text_tokens.size(1)], device=text_tokens.device)
            # print(text_len)
            progress += 1
            self._set_gr_progress(0.2 + 0.4 * (progress-1) / len(sentences), f"gpt inference latent... {progress}/{len(sentences)}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    # GenerationMode.BEAM_SAMPLE for E2E
                    # GenerationMode.SAMPLE for streaming
                    num_beams = 1
                    print("gpt inference speech...")
                    print("text_tokens: ", text_tokens)
                    codes = self.gpt.inference_speech(auto_conditioning, text_tokens,
                                                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]],
                                                                                      device=text_tokens.device),
                                                        # text_lengths=text_len,
                                                        do_sample=do_sample,
                                                        top_p=top_p,
                                                        top_k=top_k,
                                                        temperature=temperature,
                                                        num_return_sequences=autoregressive_batch_size,
                                                        length_penalty=length_penalty,
                                                        num_beams=num_beams,
                                                        repetition_penalty=repetition_penalty,
                                                        max_generate_length=max_mel_tokens,
                                                        **generation_kwargs)
                    # print("codes: ", codes)
                    # print("codes shape: ", codes.shape)
                    # print("loading pre generated codes")
                    # codes = torch.load("audio_codes_3.pt")
                    # codes = codes.cuda()
                    # print(codes.shape)
                gpt_gen_time += time.perf_counter() - m_start_time
                if not has_warned and (codes[:, -1] != self.stop_mel_token).any():
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding `max_mel_tokens` ({max_mel_tokens}). "
                        f"Input text tokens: {text_tokens.shape[1]}. "
                        f"Consider reducing `max_text_tokens_per_sentence`({max_text_tokens_per_sentence}) or increasing `max_mel_tokens`.",
                        category=RuntimeWarning
                    )
                    has_warned = True

                code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                if verbose:
                    print(codes, type(codes))
                    print(f"codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")

                # remove ultra-long silence if exits
                # temporarily fix the long silence bug.
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                if verbose:
                    print(codes, type(codes))
                    print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")
                self._set_gr_progress(0.2 + 0.4 * progress / len(sentences), f"gpt inference speech... {progress}/{len(sentences)}")
                m_start_time = time.perf_counter()
                # latent, text_lens_out, code_lens_out = \
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = \
                        self.gpt(auto_conditioning, text_tokens,
                                    torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                                    code_lens*self.gpt.mel_length_compression,
                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                    return_latent=True, clip_inputs=False)
                        
                    gpt_forward_time += time.perf_counter() - m_start_time
                    m_start_time = time.perf_counter()
                    wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                if verbose:
                    print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                # wavs.append(wav[:, :-512])
                wavs.append(wav.cpu())  # to cpu before saving
        end_time = time.perf_counter()
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> Reference audio length: {cond_mel_frame * 256 / sampling_rate:.2f} seconds")
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)

            return wav.cpu().numpy().astype(np.int16).squeeze(0)
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)
        
    def infer_batch(self, audio_prompt_list, text_list, output_path, verbose=False, max_text_tokens_per_sentence=100, sentences_bucket_max_size=8, **generation_kwargs):
        """
        Args:
            ``max_text_tokens_per_sentence``: 分句的最大token数，默认``100``，可以根据GPU硬件情况调整
                - 越小，batch 越多，推理速度越*快*，占用内存更多，可能影响质量
                - 越大，batch 越少，推理速度越*慢*，占用内存和质量更接近于非快速推理
            ``sentences_bucket_max_size``: 分句分桶的最大容量，默认``4``，可以根据GPU内存调整
                - 越大，bucket数量越少，batch越多，推理速度越*快*，占用内存更多，可能影响质量
                - 越小，bucket数量越多，batch越少，推理速度越*慢*，占用内存和质量更接近于非快速推理
        """
        print(">> start batch inference...")
        
        self._set_gr_progress(0, "start fast inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        cond_mel_list = []
        cond_mel_lens = []
        for audio_prompt in audio_prompt_list:  
            # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
            if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
                audio, sr = load_audio(audio_prompt)
                audio = torch.mean(audio, dim=0, keepdim=True)
                if audio.shape[0] > 1:
                    audio = audio[0].unsqueeze(0)
                audio = torchaudio.transforms.Resample(sr, 24000)(audio)
                cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
                cond_mel_frame = cond_mel.shape[-1]
                if verbose:
                    print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

                self.cache_audio_prompt = audio_prompt
                self.cache_cond_mel = cond_mel
            else:
                cond_mel = self.cache_cond_mel
                cond_mel_frame = cond_mel.shape[-1]
                pass
            cond_mel_list.append(cond_mel)
            cond_mel_lens.append(cond_mel_frame)
            
        cond_mel = self.pad_mel_spectrograms(cond_mel_list)
        auto_conditioning = cond_mel
        cond_mel_lengths = torch.tensor(cond_mel_lens, device=self.device)

        # text_tokens
        text_tokens_list = []
        for text in text_list:
            text_tokens_list.append(self.tokenizer.tokenize(text))
        
        # sentences = self.tokenizer.split_sentences(text_tokens_list, max_tokens_per_sentence=max_text_tokens_per_sentence)
        sentences = text_tokens_list
        
        # import ipdb; ipdb.set_trace()
        
        if verbose:
            print(">> text token count:", len(text_tokens_list))
            print("   splited sentences count:", len(sentences))
            print("   max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0

        # text processing
        all_text_tokens: List[List[torch.Tensor]] = []
        self._set_gr_progress(0.1, "text processing...")
        bucket_max_size = sentences_bucket_max_size if self.device != "cpu" else 1
        all_sentences = self.bucket_sentences(sentences, bucket_max_size=bucket_max_size)
        bucket_count = len(all_sentences)
        text_lengths = []
        if verbose:
            print(">> sentences bucket_count:", bucket_count,
                  "bucket sizes:", [(len(s), [t["idx"] for t in s]) for s in all_sentences],
                  "bucket_max_size:", bucket_max_size)
        for sentences in all_sentences:
            temp_tokens: List[torch.Tensor] = []
            all_text_tokens.append(temp_tokens)
            
            for item in sentences:
                sent = item["sent"]
                text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
                text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
                if verbose:
                    print(text_tokens)
                    print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                    # debug tokenizer
                    text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                    print("text_token_syms is same as sentence tokens", text_token_syms == sent) 
                temp_tokens.append(text_tokens)
                text_lengths.append(text_tokens.shape[-1])
        text_lengths = torch.tensor(text_lengths, device=self.device, dtype=torch.long)
        
        
        
        # Sequential processing of bucketing data
        all_batch_num = sum(len(s) for s in all_sentences)
        all_batch_codes = []
        processed_num = 0
        for item_tokens in all_text_tokens:
            batch_num = len(item_tokens)
            if batch_num > 1:
                batch_text_tokens = self.pad_tokens_cat(item_tokens)
            else:
                batch_text_tokens = item_tokens[0]
            processed_num += batch_num
            # gpt speech
            self._set_gr_progress(0.2 + 0.3 * processed_num/all_batch_num, f"gpt inference speech... {processed_num}/{all_batch_num}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(batch_text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    temp_codes = self.gpt.inference_speech(auto_conditioning, batch_text_tokens,
                                        cond_mel_lengths=cond_mel_lengths,
                                        # text_lengths=text_len,
                                        do_sample=do_sample,
                                        top_p=top_p,
                                        top_k=top_k,
                                        temperature=temperature,
                                        num_return_sequences=autoregressive_batch_size,
                                        length_penalty=length_penalty,
                                        num_beams=num_beams,
                                        repetition_penalty=repetition_penalty,
                                        max_generate_length=max_mel_tokens,
                                        **generation_kwargs)
                    all_batch_codes.append(temp_codes)
            gpt_gen_time += time.perf_counter() - m_start_time

        # gpt latent
        self._set_gr_progress(0.5, "gpt inference latents...")
        all_idxs = []
        all_latents = []
        has_warned = False
        m_start_time = time.perf_counter()
        # Compute code_lens based on stop token positions
        code_lens = self.compute_code_lens_from_stop_token(temp_codes)
        
        with torch.no_grad():
            with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                latent = \
                    self.gpt(auto_conditioning, batch_text_tokens,
                                text_lengths, temp_codes,
                                code_lens*self.gpt.mel_length_compression,
                                cond_mel_lengths=cond_mel_lengths,
                                return_latent=True, clip_inputs=False)
                gpt_forward_time += time.perf_counter() - m_start_time
                # import ipdb; ipdb.set_trace()
        del all_batch_codes, all_text_tokens, all_sentences
        # bigvgan chunk

        # bigvgan chunk decode
        self._set_gr_progress(0.7, "bigvgan decode...")
        # wav_num = 1
        # with torch.no_grad():
        #     with torch.amp.autocast(latent.device.type, enabled=self.dtype is not None, dtype=self.dtype):
        #         m_start_time = time.perf_counter()
        #         # import ipdb; ipdb.set_trace()
        #         latent = latent[wav_num].unsqueeze(0)
        #         auto_conditioning = auto_conditioning[wav_num].unsqueeze(0)
        #         wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
        #         bigvgan_time += time.perf_counter() - m_start_time
        #         wav = wav.squeeze(1)
        #         pass
        #     wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
        #     wav = wav[:,:int((code_lens[wav_num]-1.25)*self.gpt.mel_length_compression)]
        #     wavs.append(wav.cpu()) # to cpu before saving
        
        
        with torch.no_grad():
            with torch.amp.autocast(latent.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                m_start_time = time.perf_counter()
                # import ipdb; ipdb.set_trace()
                latent = latent
                auto_conditioning = auto_conditioning
                wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                bigvgan_time += time.perf_counter() - m_start_time
                wav = wav.squeeze(1)
                pass
            wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
            wav1 = wav[0,:int((code_lens[0]-1.25)*self.gpt.mel_length_compression)].unsqueeze(0)
            wav2 = wav[1,:int((code_lens[1]-1.25)*self.gpt.mel_length_compression)].unsqueeze(0)
            wav3 = wav[2,:int((code_lens[2]-1.25)*self.gpt.mel_length_compression)].unsqueeze(0)
            wav4 = wav[3,:int((code_lens[3]-1.25)*self.gpt.mel_length_compression)].unsqueeze(0)
            wavs.append(wav1.cpu()) # to cpu before saving
            wavs.append(wav2.cpu()) # to cpu before saving
            wavs.append(wav3.cpu()) # to cpu before saving
            wavs.append(wav4.cpu()) # to cpu before saving
            
        # clear cache
        end_time = time.perf_counter()
        self.torch_empty_cache()

        # wav audio output
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            # os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)
            return output_path
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)    
        
    @torch.inference_mode
    def stream_generator(self, audio_prompt, text, lang=None, output_path=None, verbose=False, max_text_tokens_per_sentence=120, **generation_kwargs):
        print("=" * 50)
        print(">> HOTTS Stream Generation Started")
        print("=" * 50)
        stream_generate_start = time.perf_counter()
        if verbose:
            print(f"Input text: {text}")
        
        # 初始化时间统计
        timing_stats = {
            'audio_processing': 0,
            'text_tokenization': 0,
            'sentence_splitting': 0,
            'gpt_generation': 0,
            'latent_extraction': 0,
            'bigvgan_synthesis': 0,
            'chunk_processing': 0,
            'total_inference': 0
        }
        
        total_start_time = time.perf_counter()
        audio_start_time = time.perf_counter()

        # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
        if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
            print("🔄 Processing audio prompt (cache miss)...")
            audio, sr = load_audio(audio_prompt)
            audio = torch.mean(audio, dim=0, keepdim=True)
            if audio.shape[0] > 1:
                audio = audio[0].unsqueeze(0)
            audio = torchaudio.transforms.Resample(sr, 24000)(audio)
            cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
            cond_mel_frame = cond_mel.shape[-1]
            if verbose:
                print(f"📊 cond_mel shape: {cond_mel.shape}, dtype: {cond_mel.dtype}")

            self.cache_audio_prompt = audio_prompt
            self.cache_cond_mel = cond_mel
        else:
            print("⚡ Using cached audio prompt...")
            cond_mel = self.cache_cond_mel
            cond_mel_frame = cond_mel.shape[-1]

        auto_conditioning = cond_mel
        timing_stats['audio_processing'] = time.perf_counter() - audio_start_time
        print(f"⏱️  Audio processing time: {timing_stats['audio_processing']:.3f}s")
        # 文本处理时间统计
        text_start_time = time.perf_counter()
        text_tokens_list = self.tokenizer.tokenize(text)
        timing_stats['text_tokenization'] = time.perf_counter() - text_start_time
        
        sentence_start_time = time.perf_counter()
        sentences = self.tokenizer.split_sentences(text_tokens_list, max_text_tokens_per_sentence)
        timing_stats['sentence_splitting'] = time.perf_counter() - sentence_start_time
        
        print(f"⏱️  Text tokenization time: {timing_stats['text_tokenization']:.3f}s")
        print(f"⏱️  Sentence splitting time: {timing_stats['sentence_splitting']:.3f}s")
        
        if verbose:
            print(f"📝 Text token count: {len(text_tokens_list)}")
            print(f"📝 Sentences count: {len(sentences)}")
            print(f"📝 Max tokens per sentence: {max_text_tokens_per_sentence}")
            print("📝 Sentences:")
            for i, sent in enumerate(sentences):
                print(f"   {i+1}: {sent}")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        # 初始化生成统计
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0
        progress = 0
        has_warned = False
        
        print(f"🎯 Starting generation for {len(sentences)} sentences...")
        print("-" * 40)
        
        for sent_idx, sent in enumerate(sentences):
            print(f"📄 Processing sentence {sent_idx + 1}/{len(sentences)}: {sent[:50]}{'...' if len(sent) > 50 else ''}")
            sentence_start_time = time.perf_counter()
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            # text_tokens = F.pad(text_tokens, (0, 1), value=1)
            if verbose:
                print(f"🔤 text_tokens shape: {text_tokens.shape}, dtype: {text_tokens.dtype}")
                # debug tokenizer
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print(f"🔤 Token validation: {text_token_syms == sent}")

            progress += 1
            gpt_start_time = time.perf_counter()
            with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                # GenerationMode.BEAM_SAMPLE for E2E
                # GenerationMode.SAMPLE for streaming
                codes_generator = self.gpt.inference_speech(auto_conditioning, text_tokens,
                                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]],
                                                                                    device=text_tokens.device),
                                                    # text_lengths=text_len,
                                                    do_sample=do_sample,
                                                    top_p=top_p,
                                                    top_k=top_k,
                                                    temperature=temperature,
                                                    num_return_sequences=autoregressive_batch_size,
                                                    length_penalty=length_penalty,
                                                    num_beams=1,
                                                    repetition_penalty=repetition_penalty,
                                                    max_generate_length=max_mel_tokens,
                                                    streaming=True,
                                                    **generation_kwargs)
                
                all_codes = []
                is_end = False
                wav_gen_prev = None
                wav_overlap = None
                overlap_wav_len = 1024
                wav_all = []
                chunk_count = 0
                gpt_gen_start = time.perf_counter()
                
                print(f"🎵 Starting GPT generation for sentence {sent_idx + 1}...")
                while not is_end:
                    try:
                        code = next(codes_generator)
                        all_codes.append(code)
                    except StopIteration:
                        is_end = True
                    
                    if is_end or len(all_codes)%20 == 0:
                        chunk_count += 1
                        gpt_chunk_time = time.perf_counter() - gpt_gen_start
                        print(f"🎵 Chunk {chunk_count}: Generated {len(all_codes)} codes in {gpt_chunk_time:.3f}s")
                        
                        codes = torch.tensor(all_codes, device=torch.device("cuda"))
                        codes = codes.to(torch.int)
                        codes = codes.unsqueeze(0)
                        if verbose:
                            print(f"🎵 codes shape: {codes.shape}")

                        code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                        if verbose:
                            print(f"🎵 code_lens: {code_lens}")

                        # remove ultra-long silence if exits
                        # temporarily fix the long silence bug.
                        silence_start_time = time.perf_counter()
                        codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                        silence_time = time.perf_counter() - silence_start_time
                        if verbose:
                            print(f"🔇 Silence removal: {silence_time:.3f}s")
                            print(f"🔇 Fixed codes shape: {codes.shape}")
                            print(f"🔇 Fixed code_lens: {code_lens}")
                        
                        latent_start_time = time.perf_counter()
                        # latent, text_lens_out, code_lens_out = \
                        with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                            # GPT latent extraction
                            latent = \
                                self.gpt(auto_conditioning, text_tokens,
                                            torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                                            code_lens*self.gpt.mel_length_compression,
                                            cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                            return_latent=True, clip_inputs=False)
                            latent_time = time.perf_counter() - latent_start_time
                            print(f"🧠 Latent extraction: {latent_time:.3f}s")
                            
                            # BigVGAN synthesis
                            bigvgan_start_time = time.perf_counter()
                            wav_gen, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                            bigvgan_time = time.perf_counter() - bigvgan_start_time
                            print(f"🎵 BigVGAN synthesis: {bigvgan_time:.3f}s")
                            
                            if verbose:
                                if wav_gen_prev is not None:
                                    print(f"🔄 wav_gen_prev shape: {wav_gen_prev.shape}")
                                if wav_overlap is not None:
                                    print(f"🔄 wav_overlap shape: {wav_overlap.shape}")
                            
                            # Chunk processing
                            chunk_start_time = time.perf_counter()
                            wav_chunk, wav_gen_prev, wav_overlap = self.handle_chunks(
                                wav_gen.squeeze(), wav_gen_prev, wav_overlap, overlap_wav_len
                            )
                            chunk_time = time.perf_counter() - chunk_start_time
                            print(f"✂️  Chunk processing: {chunk_time:.3f}s")
                        
                        # Final processing
                        final_start_time = time.perf_counter()
                        wav_chunk = torch.clamp(32767 * wav_chunk, -32767.0, 32767.0)
                        wav_chunk = wav_chunk.unsqueeze(0)
                        final_time = time.perf_counter() - final_start_time
                        
                        if verbose:
                            print(f"🎵 Final wav shape: {wav_chunk.shape}, min: {wav_chunk.min():.2f}, max: {wav_chunk.max():.2f}")
                        
                        # Update timing stats
                        timing_stats['gpt_generation'] += gpt_chunk_time
                        timing_stats['latent_extraction'] += latent_time
                        timing_stats['bigvgan_synthesis'] += bigvgan_time
                        timing_stats['chunk_processing'] += chunk_time + final_time
                        
                        chunk_total_time = time.perf_counter() - gpt_gen_start
                        time_from_begin = time.perf_counter() - stream_generate_start   
                        print(f"⏱️  Chunk {chunk_count} total time: {chunk_total_time:.3f}s")
                        print(f"⏱️  Chunk {chunk_count} total time from begin: {time_from_begin:.3f}s")
                        print("-" * 30)
                        
                        yield wav_chunk.cpu()
                
                # 句子完成后的统计
                sentence_total_time = time.perf_counter() - sentence_start_time
                print(f"✅ Sentence {sent_idx + 1} completed in {sentence_total_time:.3f}s")
                print("=" * 40)
        
        # 最终时间统计
        timing_stats['total_inference'] = time.perf_counter() - total_start_time
        
        print("\n" + "=" * 50)
        print("📊 FINAL TIMING STATISTICS")
        print("=" * 50)
        print(f"⏱️  Audio processing: {timing_stats['audio_processing']:.3f}s")
        print(f"⏱️  Text tokenization: {timing_stats['text_tokenization']:.3f}s")
        print(f"⏱️  Sentence splitting: {timing_stats['sentence_splitting']:.3f}s")
        print(f"⏱️  GPT generation: {timing_stats['gpt_generation']:.3f}s")
        print(f"⏱️  Latent extraction: {timing_stats['latent_extraction']:.3f}s")
        print(f"⏱️  BigVGAN synthesis: {timing_stats['bigvgan_synthesis']:.3f}s")
        print(f"⏱️  Chunk processing: {timing_stats['chunk_processing']:.3f}s")
        print(f"⏱️  Total inference: {timing_stats['total_inference']:.3f}s")
        print("=" * 50)
        print("🎉 Stream generation completed!")
        print("=" * 50)               

    @torch.inference_mode
    def infer_stream(self, audio_prompt, text, output_path, verbose=False, max_text_tokens_per_sentence=120, **generation_kwargs):                    
        
        generator = self.stream_generator(audio_prompt, text, output_path, verbose, max_text_tokens_per_sentence, **generation_kwargs)
        sampling_rate = 24000
        wavs = []
        for wav_chunk in generator:
            wavs.append(wav_chunk)
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)
            return output_path
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)
        
        
    def handle_chunks(self, wav_gen, wav_gen_prev, wav_overlap, overlap_len):
        """Handle chunk formatting in streaming mode"""
        wav_chunk = wav_gen[:-overlap_len]
        if wav_gen_prev is not None:
            wav_chunk = wav_gen[(wav_gen_prev.shape[0] - overlap_len) : -overlap_len]
        if wav_overlap is not None:
            # cross fade the overlap section
            if overlap_len > len(wav_chunk):
                # wav_chunk is smaller than overlap_len, pass on last wav_gen
                if wav_gen_prev is not None:
                    wav_chunk = wav_gen[(wav_gen_prev.shape[0] - overlap_len) :]
                else:
                    # not expecting will hit here as problem happens on last chunk
                    wav_chunk = wav_gen[-overlap_len:]
                return wav_chunk, wav_gen, None
            else:
                crossfade_wav = wav_chunk[:overlap_len]
                crossfade_wav = crossfade_wav * torch.linspace(0.0, 1.0, overlap_len).to(crossfade_wav.device)
                wav_chunk[:overlap_len] = wav_overlap * torch.linspace(1.0, 0.0, overlap_len).to(wav_overlap.device)
                wav_chunk[:overlap_len] += crossfade_wav

        wav_overlap = wav_gen[-overlap_len:]
        wav_gen_prev = wav_gen
        return wav_chunk, wav_gen_prev, wav_overlap
    
    
    def handle_batch_chunks(self, wav_gen, wav_gen_prev, wav_overlap, overlap_len):
        """Handle chunk formatting in streaming mode"""
        wav_chunk = wav_gen[:,:,:-overlap_len]
        if wav_gen_prev is not None:
            wav_chunk = wav_gen[:,:, (wav_gen_prev.shape[-1] - overlap_len) : -overlap_len]
        if wav_overlap is not None:
            # cross fade the overlap section
            if overlap_len > wav_chunk.shape[-1]:
                # wav_chunk is smaller than overlap_len, pass on last wav_gen
                if wav_gen_prev is not None:
                    wav_chunk = wav_gen[:,:, (wav_gen_prev.shape[-1] - overlap_len) :]
                else:
                    # not expecting will hit here as problem happens on last chunk
                    wav_chunk = wav_gen[:,:, -overlap_len:]
                return wav_chunk, wav_gen, None
            else:
                crossfade_wav = wav_chunk[:,:,:overlap_len]
                crossfade_wav = crossfade_wav * torch.linspace(0.0, 1.0, overlap_len).to(crossfade_wav.device)
                wav_chunk[:,:,:overlap_len] = wav_overlap * torch.linspace(1.0, 0.0, overlap_len).to(wav_overlap.device)
                wav_chunk[:,:,:overlap_len] += crossfade_wav

        wav_overlap = wav_gen[:,:, -overlap_len:]
        wav_gen_prev = wav_gen
        return wav_chunk, wav_gen_prev, wav_overlap
    
    
    @torch.inference_mode
    def stream_generator_batch(self, audio_prompt_list, text_list, lang_list, max_text_tokens_per_sentence=120, verbose=False, **generation_kwargs):
        if verbose:
            print("=" * 50)
            print(">> HOTTS Stream Generation Started")
            print("=" * 50)
        
        # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
        cond_mel_list = []
        cond_mel_lens = []
        
        for audio_prompt in audio_prompt_list:  
            # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
            if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
                audio, sr = load_audio(audio_prompt)
                audio = torch.mean(audio, dim=0, keepdim=True)
                if audio.shape[0] > 1:
                    audio = audio[0].unsqueeze(0)
                audio = torchaudio.transforms.Resample(sr, 24000)(audio)
                cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
                cond_mel_frame = cond_mel.shape[-1]
                self.cache_audio_prompt = audio_prompt
                self.cache_cond_mel = cond_mel
            else:
                cond_mel = self.cache_cond_mel
                cond_mel_frame = cond_mel.shape[-1]
                pass
            cond_mel_list.append(cond_mel)
            cond_mel_lens.append(cond_mel_frame)
            
        cond_mel = self.pad_mel_spectrograms(cond_mel_list)
        auto_conditioning = cond_mel
        cond_mel_lengths = torch.tensor(cond_mel_lens, device=self.device)
        
        # extract generation kwargs
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        
        
        print("lang_list: ", lang_list)
        print("text_list: ", text_list)
        
        text_tokens_list = []
        for lang, text in zip(lang_list, text_list):
            if lang == "yue":   # 粤语
                norm_text = text_normalize(text)
                phones, w2p = g2p(norm_text)
                text_tokens_list.append(phones)
            elif lang == "JA" or lang == "ja":   # 日文
                phones = g2p_ja(text)
                phones = [f"JP{phone}" for phone in phones]
                text_tokens_list.append(phones)
            elif (lang or "").lower() in ("ms", "msa", "malay"):   # 马来语（需马来 BPE tokenizer 的 checkpoint）
                text_tokens_list.append(self._tokenize_malay_epitran(text))
            else:   # 中英文
                text_tokens_list.append(self.tokenizer.tokenize(text))
                
        sentences = text_tokens_list
        text_lengths = []
        temp_tokens = []
        temp_tokens: List[torch.Tensor] = []
        for sent_idx, sent in enumerate(sentences):
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            temp_tokens.append(text_tokens)
            text_lengths.append(text_tokens.shape[-1])

        text_lengths = torch.tensor(text_lengths, device=self.device, dtype=torch.long)
        text_tokens = self.pad_tokens_cat(temp_tokens)
        
        with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
            # GenerationMode.BEAM_SAMPLE for E2E
            # GenerationMode.SAMPLE for streaming
            codes_generator = self.gpt.inference_speech(auto_conditioning, text_tokens,
                                                cond_mel_lengths=cond_mel_lengths,
                                                # text_lengths=text_len,
                                                do_sample=do_sample,
                                                top_p=top_p,
                                                top_k=top_k,
                                                temperature=temperature,
                                                num_return_sequences=autoregressive_batch_size,
                                                length_penalty=length_penalty,
                                                num_beams=1,
                                                repetition_penalty=repetition_penalty,
                                                max_generate_length=max_mel_tokens,
                                                streaming=True,
                                                **generation_kwargs)
            
            all_codes = []
            is_end = False
            wav_gen_prev = None
            wav_overlap = None
            overlap_wav_len = 1024
            chunk_count = 0
            
            while not is_end:
                try:
                    code = next(codes_generator)
                    all_codes.append(code)
                except StopIteration:
                    is_end = True
                    if verbose:
                        print("text list: ", text_list)
                        print("codes: ", codes.shape)
                        print("actual_length: ", actual_length)
                
                if is_end or len(all_codes)%20 == 0:
                    chunk_count += 1
                    codes = torch.stack(all_codes, dim=1)
                    codes = codes.to(torch.int)
                    code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                    actual_length = []
                    for i in range(codes.shape[0]):
                        if torch.any(codes[i] == self.gpt.stop_mel_token):
                            eos_positions = (codes[i] == self.gpt.stop_mel_token).nonzero(as_tuple=True)[0]
                            if (eos_positions[0].item()+1) % 20 == 0:
                                actual_length.append(eos_positions[0].item()-1)
                            else:
                                actual_length.append(eos_positions[0].item())
                        else:
                            actual_length.append(codes.shape[-1]-1)
                    code_lens = torch.tensor(code_lens, device=codes.device, dtype=codes.dtype)


                    latent_start_time = time.perf_counter()
                    # latent, text_lens_out, code_lens_out = \
                    with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                        # GPT latent extraction
                        latent = \
                            self.gpt(auto_conditioning, text_tokens,
                                        text_lengths, codes,
                                        code_lens*self.gpt.mel_length_compression,
                                        cond_mel_lengths=cond_mel_lengths,
                                        return_latent=True, clip_inputs=False)
                        latent_time = time.perf_counter() - latent_start_time
                        
                        # BigVGAN synthesis
                        wav_gen, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                        # import ipdb; ipdb.set_trace()
                        wav_chunk, wav_gen_prev, wav_overlap = self.handle_batch_chunks(
                            wav_gen, wav_gen_prev, wav_overlap, overlap_wav_len
                        )
                    # Final processing
                    wav_chunk = torch.clamp(32767 * wav_chunk, -32767.0, 32767.0)
                    yield wav_chunk.cpu(), actual_length
            
    @torch.inference_mode
    def infer_stream_batch(self, audio_prompt_list, text_list, lang_list, verbose=False, max_text_tokens_per_sentence=120, **generation_kwargs):                    
        
        generator = self.stream_generator_batch(audio_prompt_list, text_list, lang_list, max_text_tokens_per_sentence, verbose, **generation_kwargs)
        sampling_rate = 24000
        wavs = []
        time_start = time.perf_counter()
        for wav_chunk, actual_lengths in generator:
            time_end = time.perf_counter()
            print(f"time cost: {time_end - time_start:.2f} seconds")
            time_start = time_end
            wavs.append(wav_chunk)
            
        wav = torch.cat(wavs, dim=-1)
        print("actual_lengths")
        wav_length = [actual_length * self.gpt.mel_length_compression for actual_length in actual_lengths]

        # save audio
        wav = wav.cpu()  # to cpu
        for i in range(wav.shape[0]):
            wav_path = f"gen_stream_batch_{i}.wav"
            # import ipdb; ipdb.set_trace()
            save_audio(wav_path, wav[i,:, :(wav_length[i])].type(torch.int16), sampling_rate)
    
    
    def infer_yue(self, audio_prompt, text, output_path, verbose=False, max_text_tokens_per_sentence=120,lang=None, **generation_kwargs):
        print(">> start yue single inference...")
        self._set_gr_progress(0, "start inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
        if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
            audio, sr = load_audio(audio_prompt)
            audio = torch.mean(audio, dim=0, keepdim=True)
            if audio.shape[0] > 1:
                audio = audio[0].unsqueeze(0)
            audio = torchaudio.transforms.Resample(sr, 24000)(audio)
            cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
            cond_mel_frame = cond_mel.shape[-1]
            if verbose:
                print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

            self.cache_audio_prompt = audio_prompt
            self.cache_cond_mel = cond_mel
        else:
            cond_mel = self.cache_cond_mel
            cond_mel_frame = cond_mel.shape[-1]
            pass

        self._set_gr_progress(0.1, "text processing...")
        auto_conditioning = cond_mel
        norm_text = text_normalize(text)
        phones, w2p = g2p(norm_text)
        text_tokens_list = phones
        sentences = self.tokenizer.split_sentences(text_tokens_list, max_text_tokens_per_sentence)
        if verbose:
            print("text token count:", len(text_tokens_list))
            print("sentences count:", len(sentences))
            print("max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3) 
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0
        progress = 0
        has_warned = False
        for sent in sentences:
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            # text_tokens = F.pad(text_tokens, (0, 1), value=1)
            if verbose:
                print(text_tokens)
                print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                # debug tokenizer
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print("text_token_syms is same as sentence tokens", text_token_syms == sent)

            # text_len = torch.IntTensor([text_tokens.size(1)], device=text_tokens.device)
            # print(text_len)
            progress += 1
            self._set_gr_progress(0.2 + 0.4 * (progress-1) / len(sentences), f"gpt inference latent... {progress}/{len(sentences)}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    # GenerationMode.BEAM_SAMPLE for E2E
                    # GenerationMode.SAMPLE for streaming
                    # num_beams = 1
                    print("gpt inference speech...")
                    codes = self.gpt.inference_speech(auto_conditioning, text_tokens,
                                                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]],
                                                                                      device=text_tokens.device),
                                                        # text_lengths=text_len,
                                                        do_sample=do_sample,
                                                        top_p=top_p,
                                                        top_k=top_k,
                                                        temperature=temperature,
                                                        num_return_sequences=autoregressive_batch_size,
                                                        length_penalty=length_penalty,
                                                        num_beams=num_beams,
                                                        repetition_penalty=repetition_penalty,
                                                        max_generate_length=max_mel_tokens,
                                                        **generation_kwargs)
                gpt_gen_time += time.perf_counter() - m_start_time
                if not has_warned and (codes[:, -1] != self.stop_mel_token).any():
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding `max_mel_tokens` ({max_mel_tokens}). "
                        f"Input text tokens: {text_tokens.shape[1]}. "
                        f"Consider reducing `max_text_tokens_per_sentence`({max_text_tokens_per_sentence}) or increasing `max_mel_tokens`.",
                        category=RuntimeWarning
                    )
                    has_warned = True

                code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                if verbose:
                    print(codes, type(codes))
                    print(f"codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")

                # remove ultra-long silence if exits
                # temporarily fix the long silence bug.
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                if verbose:
                    print(codes, type(codes))
                    print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")
                self._set_gr_progress(0.2 + 0.4 * progress / len(sentences), f"gpt inference speech... {progress}/{len(sentences)}")
                m_start_time = time.perf_counter()
                # latent, text_lens_out, code_lens_out = \
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = \
                        self.gpt(auto_conditioning, text_tokens,
                                    torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                                    code_lens*self.gpt.mel_length_compression,
                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                    return_latent=True, clip_inputs=False)
                        
                    gpt_forward_time += time.perf_counter() - m_start_time

                    m_start_time = time.perf_counter()
                    wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                if verbose:
                    print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                # wavs.append(wav[:, :-512])
                wavs.append(wav.cpu())  # to cpu before saving
        end_time = time.perf_counter()
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> Reference audio length: {cond_mel_frame * 256 / sampling_rate:.2f} seconds")
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)

            return wav.cpu().numpy().astype(np.int16).squeeze(0)
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)
        
    def infer_ja(self, audio_prompt, text, output_path, verbose=False, max_text_tokens_per_sentence=120,lang=None, **generation_kwargs):
        print(">> start japanese single inference...")
        self._set_gr_progress(0, "start inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
        if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
            audio, sr = load_audio(audio_prompt)
            audio = torch.mean(audio, dim=0, keepdim=True)
            if audio.shape[0] > 1:
                audio = audio[0].unsqueeze(0)
            audio = torchaudio.transforms.Resample(sr, 24000)(audio)
            cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
            cond_mel_frame = cond_mel.shape[-1]
            if verbose:
                print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

            self.cache_audio_prompt = audio_prompt
            self.cache_cond_mel = cond_mel
        else:
            cond_mel = self.cache_cond_mel
            cond_mel_frame = cond_mel.shape[-1]
            pass

        self._set_gr_progress(0.1, "text processing...")
        auto_conditioning = cond_mel
        phones = g2p_ja(text)
        text_tokens_list = phones
        sentences = self.tokenizer.split_sentences(text_tokens_list, max_text_tokens_per_sentence)
        if verbose:
            print("text token count:", len(text_tokens_list))
            print("sentences count:", len(sentences))
            print("max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3) 
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0
        progress = 0
        has_warned = False
        print("sentences: ", sentences)
        print(len(sentences))
        for sent in sentences:
            sent = [f"JP{token}" for token in sent]
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            # text_tokens = F.pad(text_tokens, (0, 1), value=1)
            if verbose:
                print(text_tokens)
                print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                # debug tokenizer
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print("text_token_syms is same as sentence tokens", text_token_syms == sent)

            # text_len = torch.IntTensor([text_tokens.size(1)], device=text_tokens.device)
            # print(text_len)
            progress += 1
            self._set_gr_progress(0.2 + 0.4 * (progress-1) / len(sentences), f"gpt inference latent... {progress}/{len(sentences)}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    # GenerationMode.BEAM_SAMPLE for E2E
                    # GenerationMode.SAMPLE for streaming
                    # num_beams = 1
                    print("gpt inference speech...")
                    import ipdb; ipdb.set_trace()
                    codes = self.gpt.inference_speech(auto_conditioning, text_tokens,
                                                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]],
                                                                                      device=text_tokens.device),
                                                        # text_lengths=text_len,
                                                        do_sample=do_sample,
                                                        top_p=top_p,
                                                        top_k=top_k,
                                                        temperature=temperature,
                                                        num_return_sequences=autoregressive_batch_size,
                                                        length_penalty=length_penalty,
                                                        num_beams=num_beams,
                                                        repetition_penalty=repetition_penalty,
                                                        max_generate_length=max_mel_tokens,
                                                        **generation_kwargs)
                gpt_gen_time += time.perf_counter() - m_start_time
                if not has_warned and (codes[:, -1] != self.stop_mel_token).any():
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding `max_mel_tokens` ({max_mel_tokens}). "
                        f"Input text tokens: {text_tokens.shape[1]}. "
                        f"Consider reducing `max_text_tokens_per_sentence`({max_text_tokens_per_sentence}) or increasing `max_mel_tokens`.",
                        category=RuntimeWarning
                    )
                    has_warned = True

                code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                if verbose:
                    print(codes, type(codes))
                    print(f"codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")

                # remove ultra-long silence if exits
                # temporarily fix the long silence bug.
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                if verbose:
                    print(codes, type(codes))
                    print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")
                self._set_gr_progress(0.2 + 0.4 * progress / len(sentences), f"gpt inference speech... {progress}/{len(sentences)}")
                m_start_time = time.perf_counter()
                # latent, text_lens_out, code_lens_out = \
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = \
                        self.gpt(auto_conditioning, text_tokens,
                                    torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                                    code_lens*self.gpt.mel_length_compression,
                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                    return_latent=True, clip_inputs=False)
                        
                        
                    gpt_forward_time += time.perf_counter() - m_start_time

                    m_start_time = time.perf_counter()
                    wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                if verbose:
                    print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                # wavs.append(wav[:, :-512])
                wavs.append(wav.cpu())  # to cpu before saving
        end_time = time.perf_counter()
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> Reference audio length: {cond_mel_frame * 256 / sampling_rate:.2f} seconds")
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)

            return wav.cpu().numpy().astype(np.int16).squeeze(0)
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)

    def _tokenize_malay_epitran(self, text: str) -> List[str]:
        """
        Align with ``trainer.dataset.UNAL_Malaysia_dataset``: Epitran ``msa-Latn``,
        ``MA_`` + phone, space phone ``MA_ `` → word-piece space ``▁``.
        """
        import epitran

        if not getattr(self, "_malay_epi", None):
            self._malay_epi = epitran.Epitran("msa-Latn")
        phones = self._malay_epi.trans_list(text)
        tokens = ["MA_" + p for p in phones]
        return ["▁" if t == "MA_ " else t for t in tokens]

    def infer_malay(self, audio_prompt, text, output_path, verbose=False, max_text_tokens_per_sentence=120, lang=None, **generation_kwargs):
        """
        Malaysian Malay TTS. Use a checkpoint whose ``dataset.bpe_model`` is ``bpe_malay.model``
        (e.g. ``checkpoints/config_malay.yaml``) so ``self.tokenizer`` matches training.
        """
        print(">> start Malay (msa) single inference...")
        self._set_gr_progress(0, "start inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
            audio, sr = load_audio(audio_prompt)
            audio = torch.mean(audio, dim=0, keepdim=True)
            if audio.shape[0] > 1:
                audio = audio[0].unsqueeze(0)
            audio = torchaudio.transforms.Resample(sr, 24000)(audio)
            cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
            cond_mel_frame = cond_mel.shape[-1]
            if verbose:
                print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

            self.cache_audio_prompt = audio_prompt
            self.cache_cond_mel = cond_mel
        else:
            cond_mel = self.cache_cond_mel
            cond_mel_frame = cond_mel.shape[-1]

        self._set_gr_progress(0.1, "text processing...")
        auto_conditioning = cond_mel
        text_tokens_list = self._tokenize_malay_epitran(text)
        sentences = self.tokenizer.split_sentences(text_tokens_list, max_text_tokens_per_sentence)
        if len(sentences) == 0:
            raise ValueError("Malay tokenization produced no sentences (empty text or invalid input).")
        if verbose:
            print("text token count:", len(text_tokens_list))
            print("sentences count:", len(sentences))
            print("max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0
        progress = 0
        has_warned = False
        for sent in sentences:
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            if verbose:
                print(text_tokens)
                print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print("text_token_syms is same as sentence tokens", text_token_syms == sent)

            progress += 1
            self._set_gr_progress(0.2 + 0.4 * (progress - 1) / len(sentences), f"gpt inference latent... {progress}/{len(sentences)}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    codes = self.gpt.inference_speech(
                        auto_conditioning,
                        text_tokens,
                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                        do_sample=do_sample,
                        top_p=top_p,
                        top_k=top_k,
                        temperature=temperature,
                        num_return_sequences=autoregressive_batch_size,
                        length_penalty=length_penalty,
                        num_beams=num_beams,
                        repetition_penalty=repetition_penalty,
                        max_generate_length=max_mel_tokens,
                        **generation_kwargs,
                    )
                gpt_gen_time += time.perf_counter() - m_start_time
                if not has_warned and (codes[:, -1] != self.stop_mel_token).any():
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding `max_mel_tokens` ({max_mel_tokens}). "
                        f"Input text tokens: {text_tokens.shape[1]}. "
                        f"Consider reducing `max_text_tokens_per_sentence`({max_text_tokens_per_sentence}) or increasing `max_mel_tokens`.",
                        category=RuntimeWarning,
                    )
                    has_warned = True

                code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                if verbose:
                    print(codes, type(codes))
                    print(f"codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")

                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                if verbose:
                    print(codes, type(codes))
                    print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")
                self._set_gr_progress(0.2 + 0.4 * progress / len(sentences), f"gpt inference speech... {progress}/{len(sentences)}")
                m_start_time = time.perf_counter()
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = self.gpt(
                        auto_conditioning,
                        text_tokens,
                        torch.tensor([text_tokens.shape[-1]], device=text_tokens.device),
                        codes,
                        code_lens * self.gpt.mel_length_compression,
                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                        return_latent=True,
                        clip_inputs=False,
                    )

                    gpt_forward_time += time.perf_counter() - m_start_time

                    m_start_time = time.perf_counter()
                    wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                if verbose:
                    print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                wavs.append(wav.cpu())
        end_time = time.perf_counter()
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> Reference audio length: {cond_mel_frame * 256 / sampling_rate:.2f} seconds")
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

        wav = wav.cpu()
        if output_path:
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)

            return wav.cpu().numpy().astype(np.int16).squeeze(0)
        else:
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)

    def infer_hoho(self, audio_prompt, text, output_path, verbose=False, max_text_tokens_per_sentence=120,lang=None, **generation_kwargs):
        def tokenize_text(text):
            import re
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

        print(">> start special hoho single inference...")
        self._set_gr_progress(0, "start inference...")
        if verbose:
            print(f"origin text:{text}")
        start_time = time.perf_counter()

        # 如果参考音频改变了，才需要重新生成 cond_mel, 提升速度
        if self.cache_cond_mel is None or self.cache_audio_prompt != audio_prompt:
            audio, sr = load_audio(audio_prompt)
            audio = torch.mean(audio, dim=0, keepdim=True)
            if audio.shape[0] > 1:
                audio = audio[0].unsqueeze(0)
            audio = torchaudio.transforms.Resample(sr, 24000)(audio)
            cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
            cond_mel_frame = cond_mel.shape[-1]
            if verbose:
                print(f"cond_mel shape: {cond_mel.shape}", "dtype:", cond_mel.dtype)

            self.cache_audio_prompt = audio_prompt
            self.cache_cond_mel = cond_mel
        else:
            cond_mel = self.cache_cond_mel
            cond_mel_frame = cond_mel.shape[-1]
            pass

        self._set_gr_progress(0.1, "text processing...")
        auto_conditioning = cond_mel
        text_tokens_list = tokenize_text(text)
        sentences = self.tokenizer.split_sentences(text_tokens_list, max_text_tokens_per_sentence)
        if verbose:
            print("text token count:", len(text_tokens_list))
            print("sentences count:", len(sentences))
            print("max_text_tokens_per_sentence:", max_text_tokens_per_sentence)
            print(*sentences, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 1.0)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3) 
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 600)
        sampling_rate = 24000
        # lang = "EN"
        # lang = "ZH"
        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        bigvgan_time = 0
        progress = 0
        has_warned = False
        print("sentences: ", sentences)
        print(len(sentences))
        for sent in sentences:
            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            # text_tokens = F.pad(text_tokens, (0, 1), value=1)
            if verbose:
                print(text_tokens)
                print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                # debug tokenizer
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print("text_token_syms is same as sentence tokens", text_token_syms == sent)

            # text_len = torch.IntTensor([text_tokens.size(1)], device=text_tokens.device)
            # print(text_len)
            progress += 1
            self._set_gr_progress(0.2 + 0.4 * (progress-1) / len(sentences), f"gpt inference latent... {progress}/{len(sentences)}")
            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    # GenerationMode.BEAM_SAMPLE for E2E
                    # GenerationMode.SAMPLE for streaming
                    # num_beams = 1
                    print("gpt inference speech...")
                    print("text_tokens: ", text_tokens)
                    codes = self.gpt.inference_speech(auto_conditioning, text_tokens,
                                                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]],
                                                                                      device=text_tokens.device),
                                                        # text_lengths=text_len,
                                                        do_sample=do_sample,
                                                        top_p=top_p,
                                                        top_k=top_k,
                                                        temperature=temperature,
                                                        num_return_sequences=autoregressive_batch_size,
                                                        length_penalty=length_penalty,
                                                        num_beams=num_beams,
                                                        repetition_penalty=repetition_penalty,
                                                        max_generate_length=max_mel_tokens,
                                                        **generation_kwargs)
                gpt_gen_time += time.perf_counter() - m_start_time
                if not has_warned and (codes[:, -1] != self.stop_mel_token).any():
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding `max_mel_tokens` ({max_mel_tokens}). "
                        f"Input text tokens: {text_tokens.shape[1]}. "
                        f"Consider reducing `max_text_tokens_per_sentence`({max_text_tokens_per_sentence}) or increasing `max_mel_tokens`.",
                        category=RuntimeWarning
                    )
                    has_warned = True

                code_lens = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
                if verbose:
                    print(codes, type(codes))
                    print(f"codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")

                # remove ultra-long silence if exits
                # temporarily fix the long silence bug.
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)
                if verbose:
                    print(codes, type(codes))
                    print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")
                self._set_gr_progress(0.2 + 0.4 * progress / len(sentences), f"gpt inference speech... {progress}/{len(sentences)}")
                m_start_time = time.perf_counter()
                # latent, text_lens_out, code_lens_out = \
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = \
                        self.gpt(auto_conditioning, text_tokens,
                                    torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                                    code_lens*self.gpt.mel_length_compression,
                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                    return_latent=True, clip_inputs=False)
                        
                    gpt_forward_time += time.perf_counter() - m_start_time

                    m_start_time = time.perf_counter()
                    wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1, 2))
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                if verbose:
                    print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                # wavs.append(wav[:, :-512])
                wavs.append(wav.cpu())  # to cpu before saving
        end_time = time.perf_counter()
        self._set_gr_progress(0.9, "save audio...")
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> Reference audio length: {cond_mel_frame * 256 / sampling_rate:.2f} seconds")
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

        # save audio
        wav = wav.cpu()  # to cpu
        if output_path:
            # 直接保存音频到指定路径中
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_audio(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)

            return codes, wav
        else:
            # 返回以符合Gradio的格式要求
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            return (sampling_rate, wav_data)

        
        
    

if __name__ == "__main__":
    tts = HOTTS(
        cfg_path="checkpoints/config_malay.yaml", 
        model_dir="checkpoints", 
        gpt_ckpt="outputs/checkpoints_Malaya_0420/gpt_freeze_yue_epoch_20.pth",
        is_fp16=False, 
        use_cuda_kernel=True)

    
    # prompt_wav="test/test_data/Andy_Lau_cut6.wav"
    prompt_wav="test/test_data/Donald_Trump_cut6.wav"
    # target_text = "Selamat datang ke sesi ujian suara ini."
    # target_text = "Kanak-kanak itu sedang memerhatikan burung-burung yang hinggap di atas dahan pohon mangga."
    target_text = "Sesetengah daripada mereka berasa sangat gembira apabila melihat pelangi yang muncul selepas hujan lebat petang tadi."
    # tts.infer_malay(audio_prompt=prompt_wav, text=target_text, output_path="malay_output/malay_sound.wav", verbose=False)
    # tts.infer_malay(audio_prompt=prompt_wav, text=target_text, output_path="malay_output/malay_sound_2.wav", verbose=False)
    # tts.infer_malay(audio_prompt=prompt_wav, text=target_text, output_path="malay_output/malay_sound_3.wav", verbose=False)
    # tts.infer_malay(audio_prompt=prompt_wav, text=target_text, output_path="malay_output/malay_sound_4.wav", verbose=False)
    
    text_list = [target_text]
    lang_list = ["malay"]
    tts.infer_stream_batch(audio_prompt_list=[prompt_wav], text_list=text_list, lang_list=lang_list, verbose=False)
    tts.infer_stream_batch(audio_prompt_list=[prompt_wav], text_list=text_list, lang_list=lang_list, verbose=False)
    tts.infer_stream_batch(audio_prompt_list=[prompt_wav], text_list=text_list, lang_list=lang_list, verbose=False)
    
    exit()
    
    # tts = HOTTS(
    #     cfg_path="checkpoints/config_yue.yaml", 
    #     model_dir="checkpoints", 
    #     gpt_ckpt="checkpoints/gpt_tuned_yue.pth",
    #     # gpt_ckpt="checkpoints/gpt.pth",
    #     is_fp16=False, 
    #     use_cuda_kernel=True)
    
    # # text = "学妹的胸好软，好喜欢把学妹的乳头含进去了。学妹也很舒服吧。"
    # # text = "唔…嗯…不要…啊，慢一点…嗯嗯，啊…好…好奇怪…啊啊，停…停一下…嗯，啊啊…太…太快了…嗯嗯，啊…"
    # # text = "嗯,啊，不要,啊啊，慢点.嗯嗯，啊！"
    # # prompt_wav="wavs/really_special_sound3.wav"
    # prompt_wav="test/special/normal_case.wav"
    # tts.infer(audio_prompt=prompt_wav, text=text, output_path="special_sound_normal.wav", verbose=False)
    # prompt_wav="test/special/mix_long_case.wav"
    # tts.infer(audio_prompt=prompt_wav, text=text, output_path="special_sound_mix_long.wav", verbose=False)
    # prompt_wav="test/special/mix_short_case.wav"
    # tts.infer(audio_prompt=prompt_wav, text=text, output_path="special_sound_mix_short.wav", verbose=False)
    # prompt_wav="test/special/special_case.wav"
    # tts.infer(audio_prompt=prompt_wav, text=text, output_path="special_sound_special.wav", verbose=False)

    
    # exit()
    # text = "喺呢個陽光明媚嘅周末，我哋一家人去咗維多利亞公園散步，仲試咗啲新鮮嘅街頭小食，感覺真係好開心!"
    # text = "各位朋友，喺講《三國演義》之前啊，我唸一首詞畀大家聽下吓。"
    text = "大家好，我叫史蒂夫，很高兴认识大家"
    # text = "喺呢個陽光明媚嘅周末"
    # text = "在一个阳光明媚的周末，我去了公园散步，看到了很多美丽的花朵和鸟儿"
    # text = "我今日去街市買菜，見到一啲好新鮮嘅菜。有條魚好肥美，我即刻買咗。仲有啲蘋果同南瓜，都好靚。不過啲菜價有啲貴，我同檔主傾咗陣，佢畀咗啲折扣。"
    tts = HOTTS(cfg_path="checkpoints/config.yaml", 
                    model_dir="checkpoints", 
                    gpt_ckpt="checkpoints/gpt.pth",
                    
                    # gpt_ckpt="checkpoints_yue_UNALdataset_nopretrain_1008/gpt_freeze_yue_epoch_2.pth",
                    # gpt_ckpt="checkpoints_yue_UNALdataset_nopretrain_811/gpt_freeze_yue_epoch_4.pth",
                    # gpt_ckpt="checkpoints_yue_zoeng_nopretrain_827/gpt_freeze_yue_epoch_24.pth",
                    # gpt_ckpt="checkpoints_yue_zoeng_nopretrain_903/gpt_freeze_yue_epoch_2.pth",
                    is_fp16=False, 
                    use_cuda_kernel=True)

    ### 暂时不需要克隆跨语言
    # prompt_wav="test/test_data/Donald_Trump.wav"
    # tts.infer_yue(audio_prompt=prompt_wav, text=text, output_path="gen_yue6_test_trump.wav", verbose=False)
    # prompt_wav="test/test_data/Andy_Lau_cut6.wav"
    # tts.infer_yue(audio_prompt=prompt_wav, text=text, output_path="gen_yue6_test_andy.wav", verbose=False)
    # prompt_wav="test/test_data/jay_zh.wav"
    # tts.infer_yue(audio_prompt=prompt_wav, text=text, output_path="gen_yue6_test_jay.wav", verbose=False)
    # text = "AI is advancing rapidly"
    prompt_wav="test/test_data/Donald_Trump_cut6.wav"
    tts.infer(audio_prompt=prompt_wav, text=text, output_path="gen_yue6_test_trump_cn.wav", verbose=False)
    exit()
    text = "We know technology is advancing quickly, but AI is moving even faster"
    prompt_wav="test/test_data/jay_zh.wav"
    tts.infer(audio_prompt=prompt_wav, text=text, output_path="gen_yue6_test_jay_cn.wav", verbose=False)
    text = "Technology is advancing rapidly"
    prompt_wav="test/test_data/Andy_Lau_cut6.wav"
    tts.infer(audio_prompt=prompt_wav, text=text, output_path="gen_yue6_test_andy_cn.wav", verbose=False)
    