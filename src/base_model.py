from dataclasses import dataclass
from pathlib import Path
import sys



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
from omegaconf import OmegaConf

try:
    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.ho_model.layers.transformer import TraditionalTransformer
    from src.ho_model.utils.config import Qwen3_06BConfig, load_config
    from src.ho_model.utils.pos import RoPE_V1 as RoPE
except ImportError:
    from src_qt.ho_model.layers.transformer import TraditionalTransformer
    from src_qt.ho_model.utils.config import Qwen3_06BConfig, load_config
    from src_qt.ho_model.utils.pos import RoPE_V1 as RoPE


@dataclass
class AGTTSConfig(Qwen3_06BConfig):
    codec_size: int = 4096
    speaker_dim: int = 192
    text_loss_weight: float = 0.01


class AGTTSModel(nn.Module):
    def __init__(self, config_path=ROOT / "src/agtts_config.yaml", config=None):
        super().__init__()
        self.config = config or load_config(config_path, AGTTSConfig)
        cfg = self.config
        self.audio_offset = cfg.vocab_size
        self.audio_eos, self.audio_bos, self.audio_pad = [cfg.codec_size + i for i in range(3)]
        self.pad_id = self.audio_offset + self.audio_pad
        # 输入共用一张 embedding，输出 head 使用各自的局部 ID。
        self.embedding = nn.Embedding(self.pad_id + 1, cfg.embedding_dim, padding_idx=self.pad_id)
        self.speaker_projection = nn.Linear(cfg.speaker_dim, cfg.embedding_dim)
        self.pos_emb = RoPE(cfg.pos_config)
        self.blocks = nn.ModuleList(
            TraditionalTransformer(cfg.transformer_config) for _ in range(cfg.num_layers)
        )
        self.pre_norm = nn.RMSNorm(cfg.embedding_dim)
        self.text_head = nn.Linear(cfg.embedding_dim, cfg.vocab_size, bias=False)
        self.wav_head = nn.Linear(cfg.embedding_dim, cfg.codec_size + 1, bias=False)
        self._cache_length = 0
    
    def reset_cache(self):
        self._cache_length = 0
        for block in self.blocks:
            block.attention.reset_cache()

    def model_forward(
        self, input_ids, speaker_embedding,
        *,
        use_cache: bool = False
    ):
        x = self.embedding(input_ids)
        
        if not use_cache or self._cache_length == 0:
            # 完整前向/缓存 prefill 都从新序列开始，不依赖某一层的缓存类型。
            self.reset_cache()
            # speaker condition 只在序列开头注入，decode 使用缓存中的条件。
            speaker = self.speaker_projection(F.normalize(speaker_embedding, dim=-1))
            # 第 0 位 ID 只是占位，真正输入的是连续 speaker condition。
            x = torch.cat([speaker[:, None], x[:, 1:]], dim=1)

        length = input_ids.size(1)
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        if not use_cache: # 训练模式，考虑batch size
            mask = mask[None, None] & (input_ids != self.pad_id)[:, None, None, :]
        else:
            mask = mask & (input_ids != self.pad_id)[:, :]
        n_ckpt = self.config.num_checkpoints
        for i, layer in enumerate(self.blocks):
            if self.training and n_ckpt > 1 and i % n_ckpt != 0:
                x = checkpoint(lambda h, layer=layer: layer(h, self.pos_emb, mask, use_cache=use_cache), x, use_reentrant=False)
            else:
                x = layer(x, self.pos_emb, mask, use_cache=use_cache)
        if use_cache:
            self._cache_length += input_ids.size(1)
        return self.pre_norm(x)

    def make_batch(self, text_input_ids, audio_input_ids):
        if not len(text_input_ids) or len(text_input_ids) != len(audio_input_ids):
            raise ValueError("文本与音频的 batch 大小必须一致且非空")
        device = self.embedding.weight.device
        inputs, text_targets, audio_targets = [], [], []
        for text, audio in zip(text_input_ids, audio_input_ids):
            text = text.to(device).long().flatten()
            audio = audio.to(device).long().flatten()
            if len(text) < 3 or len(audio) == 0:
                raise ValueError("文本需包含 BOS/EOS，音频不能为空")
            if not ((text >= 0).all() and (text < self.config.vocab_size).all()):
                raise ValueError("text token 越界")
            if not ((audio >= 0).all() and (audio < self.config.codec_size).all()):
                raise ValueError("codec token 越界")
            # speaker + TEXT_BOS/text/TEXT_EOS + AUDIO_BOS/audio/AUDIO_EOS。
            ids = torch.cat([text.new_zeros(1), text,
                             text.new_tensor([self.audio_offset + self.audio_bos]),
                             audio + self.audio_offset,
                             text.new_tensor([self.audio_offset + self.audio_eos])])
            tt, at = torch.full_like(ids, -100), torch.full_like(ids, -100)
            # target 已右移，计算 loss 时不再 shift。
            tt[1:len(text)] = text[1:]
            start = 1 + len(text)
            at[start:start + len(audio)] = audio
            at[start + len(audio)] = self.audio_eos
            inputs.append(ids)
            text_targets.append(tt)
            audio_targets.append(at)
        return (pad_sequence(inputs, batch_first=True, padding_value=self.pad_id),
                pad_sequence(text_targets, batch_first=True, padding_value=-100),
                pad_sequence(audio_targets, batch_first=True, padding_value=-100))

    def forward(self, text_input_ids, audio_input_ids, speaker_embedding):
        ids, tt, at = self.make_batch(text_input_ids, audio_input_ids)
        hidden = self.model_forward(ids, speaker_embedding.to(ids.device))
        # 只在有效位置计算 head，避免大词表乘上全部 padding。
        text_loss = F.cross_entropy(self.text_head(hidden[tt != -100]).float(), tt[tt != -100])
        audio_loss = F.cross_entropy(self.wav_head(hidden[at != -100]).float(), at[at != -100])
        loss = audio_loss + self.config.text_loss_weight * text_loss
        return {"loss": loss, "text_loss": text_loss, "audio_loss": audio_loss}

    @torch.inference_mode()
    def generate(self, text_ids, speaker_embedding, max_new_tokens=1500,
                 temperature=0.8, top_k=25, top_p=0.8):
        device = self.embedding.weight.device
        ids = torch.tensor([[0] + list(text_ids) + [self.audio_offset + self.audio_bos]], device=device)
        speaker_embedding = speaker_embedding.to(device).reshape(1, -1)
        codes, ended = [], False
        if ids.size(1) >= self.config.pos_config.max_len:
            raise ValueError("文本前缀超过最大长度")
        for _ in range(min(max_new_tokens, self.config.pos_config.max_len - ids.size(1))):
            logits = self.wav_head(self.model_forward(ids, speaker_embedding)[:, -1]).float()[0]
            if temperature > 0:
                logits = logits / temperature
                if top_k > 0:
                    logits[logits < logits.topk(min(top_k, len(logits))).values[-1]] = -torch.inf
                if top_p < 1:
                    values, order = logits.sort(descending=True)
                    remove = values.softmax(-1).cumsum(-1) > top_p
                    remove[1:] = remove[:-1].clone()
                    remove[0] = False
                    logits[order[remove]] = -torch.inf
                token = torch.multinomial(logits.softmax(-1), 1).item()
            else:
                token = logits.argmax().item()
            if token == self.audio_eos:
                ended = True
                break
            codes.append(token)
            ids = torch.cat([ids, ids.new_tensor([[token + self.audio_offset]])], dim=1)
        return codes, ended
    

    @torch.inference_mode()
    def stream_generate(self, text_ids, speaker_embedding, max_new_tokens=1500,
                 temperature=0.8, top_k=25, top_p=0.8):
        device = self.embedding.weight.device
        ids = torch.tensor([[0] + list(text_ids) + [self.audio_offset + self.audio_bos]], device=device)
        speaker_embedding = speaker_embedding.to(device).reshape(1, -1)
        codes, ended = [], False
        if ids.size(1) >= self.config.pos_config.max_len:
            raise ValueError("文本前缀超过最大长度")
        # 每次生成前重置 cache
        self.reset_cache()
        for generate_idx in range(min(max_new_tokens, self.config.pos_config.max_len - ids.size(1))):
            transformer_output = self.model_forward(ids, speaker_embedding, use_cache=True)
            transformer_output = transformer_output[:, -1]  # 这里取最后一个token做prediction

            logits = self.wav_head(transformer_output).float()[0]
            if temperature > 0:
                logits = logits / temperature
                if top_k > 0:
                    logits[logits < logits.topk(min(top_k, len(logits))).values[-1]] = -torch.inf
                if top_p < 1:
                    values, order = logits.sort(descending=True)
                    remove = values.softmax(-1).cumsum(-1) > top_p
                    remove[1:] = remove[:-1].clone()
                    remove[0] = False
                    logits[order[remove]] = -torch.inf
                token = torch.multinomial(logits.softmax(-1), 1).item()
            else:
                token = logits.argmax().item()
            if token == self.audio_eos:
                ended = True
                break
            codes.append(token)
            ids = ids.new_tensor([[token + self.audio_offset]])
            if generate_idx > self.config.pos_config.max_len:
                break
        return codes, ended


def config_from_dict(data):
    data = dict(data)
    data.pop("dropout", None)  # 兼容旧 checkpoint 配置，不再创建或使用该层。
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(AGTTSConfig), data))


if __name__ == "__main__":
    model = AGTTSModel().eval().cuda()
    # 与 train_tts 相同：一维 token 列表 + speaker_dim 维向量，不在这里加载 checkpoint。
    text_ids = [0]
    speaker_embedding = torch.zeros(model.config.speaker_dim).cuda()
    codes, ended = model.generate(text_ids, speaker_embedding, max_new_tokens=1000, temperature=0)
    print(codes)
    print(ended)