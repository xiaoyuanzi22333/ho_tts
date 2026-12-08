"""最初那版图像 AR：Post-LN、无 lm_head 前 RMSNorm、无 QK-Norm。

相对最初只修 RoPE / attention 轴：先 (B, L, H, D) 旋转，再转到 (B, H, L, D) 做点积，
合头前再转回来。用来和现在的 Pre-LN + 层末 Norm 对照。
"""

import sys
from pathlib import Path

_QT_ROOT = Path(__file__).resolve().parents[3]
if str(_QT_ROOT) not in sys.path:
    sys.path.insert(0, str(_QT_ROOT))

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.ho_model.utils.attention import calculate_attn_scores
from src.ho_model.utils.config import AttentionConfig, Qwen3_06BConfig, TransformerConfig, load_config
from src.ho_model.utils.mlp import SwiGLU
from src.ho_model.utils.pos import RoPE_V1 as RoPE


_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "qwen_agimg.yaml"


class PostNormAttention(nn.Module):
    """最初的 TraditionalAttention：无 QK-Norm，只修正 RoPE 轴。"""

    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.head_num = config.head_num
        self.head_dim = config.head_dim
        self.input_dim = config.in_dim
        self.embed_dim = self.head_num * self.head_dim
        self.attn_func = calculate_attn_scores

        self.q = nn.Linear(self.input_dim, self.embed_dim, bias=False)
        self.k = nn.Linear(self.input_dim, self.embed_dim, bias=False)
        self.v = nn.Linear(self.input_dim, self.embed_dim, bias=False)
        self.o = nn.Linear(self.embed_dim, self.input_dim, bias=False)

    def forward(self, inp: torch.Tensor, pos_emb: RoPE, attn_mask: torch.Tensor | None = None):
        assert inp.ndim == 3, "input should be of shape (batch_size, seq_len, embed_dim)"
        if attn_mask is not None:
            assert attn_mask.shape[-1] == inp.shape[1], "attention mask should have the same length as input"

        q = self.q(inp)
        k = self.k(inp)
        v = self.v(inp)
        q = q.view(inp.shape[0], inp.shape[1], self.head_num, self.head_dim)
        k = k.view(inp.shape[0], inp.shape[1], self.head_num, self.head_dim)
        v = v.view(inp.shape[0], inp.shape[1], self.head_num, self.head_dim)
        q = pos_emb(q)
        k = pos_emb(k)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

        attn_score = self.attn_func(q, k, v, attn_mask=attn_mask)
        attn_score = attn_score.transpose(1, 2).contiguous().view(
            inp.shape[0], inp.shape[1], self.embed_dim
        )
        return self.o(attn_score)


class PostNormTransformer(nn.Module):
    """最初的一层：Attn → 残差 → RMSNorm → MLP → 残差 → RMSNorm。"""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim
        self.attention = PostNormAttention(config.attention_config)
        self.mlp = SwiGLU(self.input_dim, self.hidden_dim)
        self.post_attn_norm = nn.RMSNorm(self.input_dim)
        self.post_mlp_norm = nn.RMSNorm(self.input_dim)

    def forward(
        self,
        inp: torch.Tensor,
        pos_emb: RoPE,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out = self.attention(inp, pos_emb, attn_mask=attn_mask)
        attn_out = self.post_attn_norm(attn_out + inp)

        mlp_out = self.mlp(attn_out)
        mlp_out = self.post_mlp_norm(mlp_out + attn_out)
        return mlp_out


class Qwen3PostNorm(nn.Module):
    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG):
        super().__init__()
        self.config = load_config(config_path, Qwen3_06BConfig)
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.embedding_dim)
        self.pos_emb = RoPE(self.config.pos_config)
        self.blocks = nn.ModuleList(
            PostNormTransformer(self.config.transformer_config)
            for _ in range(self.config.num_layers)
        )
        self.lm_head = nn.Linear(self.config.embedding_dim, self.config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, causal_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embedding(input_ids)
        n_ckpt = self.config.num_checkpoints
        for i, layer in enumerate(self.blocks):
            use_ckpt = self.training and n_ckpt > 1 and (i % n_ckpt != 0)
            if use_ckpt:
                x = checkpoint(
                    lambda h, layer=layer: layer(h, self.pos_emb, causal_mask),
                    x,
                    use_reentrant=False,
                )
            else:
                x = layer(x, self.pos_emb, causal_mask)
        return self.lm_head(x)


if __name__ == "__main__":
    model = Qwen3PostNorm()
    input_ids = torch.randint(0, model.config.vocab_size, (2, 16))
    mask = torch.tril(torch.ones(16, 16))
    print(model(input_ids, mask).shape)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6)
