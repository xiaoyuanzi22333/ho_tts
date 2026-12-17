from typing import List
import torchaudio
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
from pathlib import Path
sys.path.append("/mnt/data2_hdd/ho/tts")
try:
    from src.ho_model.layers.transformer import TraditionalTransformer
    from src.ho_model.utils.config import Qwen3_06BConfig, load_config
    from src.ho_model.utils.pos import RoPE_V1 as RoPE
except ImportError:
    sys.path.append("/mnt/data2_hdd/ho/qt")
    from src_qt.ho_model.layers.transformer import TraditionalTransformer
    from src_qt.ho_model.utils.config import Qwen3_06BConfig, load_config
    from src_qt.ho_model.utils.pos import RoPE_V1 as RoPE
from torch.utils.checkpoint import checkpoint

_DEFAULT_CONFIG = "/mnt/data2_hdd/ho/tts/src/agtts_config.yaml"


class AGTTSModel(torch.nn.Module):
    def __init__(self,
        config_path: str | Path = _DEFAULT_CONFIG
    ):
        super().__init__()
        self.config = load_config(config_path, Qwen3_06BConfig)
        self.codec_size = 4096+1 # last token for BOS and EOS
        # 0~1606 for text and 1607~5703 for audio and 5704 for BOS and EOS
        self.BOS_EOS_token = 5704
        self.embedding = nn.Embedding(self.codec_size+self.config.vocab_size+1, self.config.embedding_dim)
        self.pos_emb = RoPE(self.config.pos_config)
        self.blocks = nn.ModuleList(
            TraditionalTransformer(self.config.transformer_config)
            for _ in range(self.config.num_layers)
        )
        self.pre_norm = nn.RMSNorm(self.config.embedding_dim)
        # 这个没用，至少暂时没用
        # self.lm_head = nn.Linear(self.config.embedding_dim, self.config.vocab_size, bias=False)
        self.wav_head = nn.Linear(self.config.embedding_dim, self.codec_size+1, bias=False) # +1 for BOS and EOS
    
    
    def model_forward(self, input_ids: torch.Tensor, causal_mask: torch.Tensor|None = None) -> torch.Tensor:
        x = self.embedding(input_ids)
        n_ckpt = self.config.num_checkpoints
        for i, layer in enumerate(self.blocks):
            # num_checkpoints<=1：全部实算。>1：每 n 层留一层实算，其余重计算。
            use_ckpt = self.training and n_ckpt > 1 and (i % n_ckpt != 0)
            if use_ckpt:
                x = checkpoint(
                    lambda h, layer=layer: layer(h, self.pos_emb, causal_mask),
                    x,
                    use_reentrant=False,
                )
            else:
                x = layer(x, self.pos_emb, causal_mask)
        x = self.pre_norm(x)
        x = self.wav_head(x)
        return x

    
    def train_step(self, text_input_ids: List[torch.Tensor], audio_input_ids: List[torch.Tensor]) -> torch.Tensor:
        audio_input_ids = [audio_input_id + self.config.vocab_size for audio_input_id in audio_input_ids] # 这里把audio的input_ids偏移到text的后面
        # 先拼接text和audio并且padding到相同长度
        input_ids = []
        text_lengths = []
        audio_lengths = []
        for text_input_id, audio_input_id in zip(text_input_ids, audio_input_ids):
            input_id = torch.cat([
                text_input_id.unsqueeze(0), 
                torch.full((1, 1), self.BOS_EOS_token, device=text_input_id.device), 
                audio_input_id.squeeze(0), 
                torch.full((1, 1), self.BOS_EOS_token, device=audio_input_id.device)], 
                dim=-1
            )
            input_ids.append(input_id)
            text_lengths.append(text_input_id.size(-1))
            audio_lengths.append(audio_input_id.size(-1))
        max_length = max(t + a for t, a in zip(text_lengths, audio_lengths)) + 2 # +2 for BOS and EOS
        padded_input_ids = []
        for input_id, text_length, audio_length in zip(input_ids, text_lengths, audio_lengths):
            input_id = F.pad(input_id, (0, max_length - text_length - audio_length - 2), value=self.BOS_EOS_token)
            padded_input_ids.append(input_id)
        input_ids = torch.cat(padded_input_ids, dim=0)
        causal_mask = torch.tril(torch.ones(max_length, max_length)).cuda()
        # 这里除了causal_mask还要整理target_output_ids, ignore_index = -100
        output = self.model_forward(input_ids, causal_mask)
        target_output_ids = torch.cat([input_ids[:, 1:], input_ids.new_full((input_ids.size(0), 1), -100)], dim=1)
        ignore = (target_output_ids < self.config.vocab_size) | (target_output_ids == self.BOS_EOS_token)
        target_output_ids = target_output_ids.masked_fill(ignore, -100)
        eos_idx = torch.tensor([t + a for t, a in zip(text_lengths, audio_lengths)], device=input_ids.device)
        target_output_ids[torch.arange(input_ids.size(0), device=input_ids.device), eos_idx] = self.BOS_EOS_token
        # 这里要把audio id的offset给去掉，因为audio id是从1607开始的
        target_output_ids = torch.where(target_output_ids != -100, target_output_ids-self.config.vocab_size, target_output_ids)
        # 计算loss
        loss = F.cross_entropy(output.transpose(1, 2), target_output_ids, ignore_index=-100)
        return loss
    
    def forward(self, text_input_ids: List[torch.Tensor], audio_input_ids: List[torch.Tensor]) -> List[torch.Tensor]:
        return self.train_step(text_input_ids, audio_input_ids)


if __name__ == "__main__":
    model = AGTTSModel().cuda()
    import ipdb; ipdb.set_trace()
    text_input_ids = torch.randint(0, 1606, (1, 10)).cuda()
    audio_input_ids = torch.randint(0, 4096, (1, 10)).cuda()
    loss = model.train_step(text_input_ids, audio_input_ids)
    print(loss)