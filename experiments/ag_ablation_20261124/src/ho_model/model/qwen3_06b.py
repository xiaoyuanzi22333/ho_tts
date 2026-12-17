import os
import sys
sys.path.append("/mnt/data2_hdd/qt")

from pathlib import Path
import torch
import torch.nn as nn

from src.ho_model.layers.transformer import TraditionalTransformer
from src.ho_model.utils.config import Qwen3_06BConfig, load_config
from src.ho_model.utils.pos import RoPE_V1 as RoPE
from torch.utils.checkpoint import checkpoint


_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "qwen3_06b.yaml"


class Qwen3_06B(nn.Module):
    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG):
        super().__init__()
        self.config = load_config(config_path, Qwen3_06BConfig)
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.embedding_dim)
        self.pos_emb = RoPE(self.config.pos_config)
        self.blocks = nn.ModuleList(
            TraditionalTransformer(self.config.transformer_config)
            for _ in range(self.config.num_layers)
        )
        self.pre_norm = nn.RMSNorm(self.config.embedding_dim)
        self.lm_head = nn.Linear(self.config.embedding_dim, self.config.vocab_size, bias=False)
    
    
    def forward(self, input_ids: torch.Tensor, causal_mask: torch.Tensor|None = None) -> torch.Tensor:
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
        x = self.lm_head(x)
        return x


if __name__ == "__main__":
    model = Qwen3_06B()
    model = model.to("cuda").to(torch.bfloat16)
    torch.cuda.empty_cache()
    import ipdb; ipdb.set_trace()
    
    [param.requires_grad_(False) for param in model.parameters()]
    input_ids = torch.randint(0, model.config.vocab_size, (4, 20))
    input_ids = input_ids.to("cuda")
    output = model(input_ids)
    print(output.shape)
    import ipdb; ipdb.set_trace()