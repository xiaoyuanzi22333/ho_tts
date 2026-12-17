from src.ho_model.utils.mlp import SwiGLU
from src.ho_model.utils.attention import TraditionalAttention
from src.ho_model.utils.config import TransformerConfig
from src.ho_model.utils.pos import RoPE_V0
import torch
import torch.nn as nn


class TraditionalTransformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
    ):
        super().__init__()
        self.config = config
        self.attn_cfg = config.attention_config
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim
        
        self.pre_attn_norm = nn.RMSNorm(self.input_dim)
        self.pre_mlp_norm = nn.RMSNorm(self.input_dim)
        
        self.attention = TraditionalAttention(self.attn_cfg)
        self.mlp = SwiGLU(self.input_dim, self.hidden_dim)
        

    def forward(
        self,
        inp: torch.Tensor,
        pos_emb: RoPE_V0,
        attn_mask: torch.Tensor|None = None,
    ) -> torch.Tensor:
        x = inp
        inp = self.pre_attn_norm(inp)
        attn_out = self.attention(inp, pos_emb, attn_mask=attn_mask)
        attn_out += x
        
        x = attn_out
        attn_out = self.pre_mlp_norm(attn_out)
        mlp_out = self.mlp(attn_out)
        mlp_out += x
        
        return mlp_out


if __name__ == "__main__":
    config = TransformerConfig()
    transformer = TraditionalTransformer(config)
    from src.ho_model.utils.config import RoPE_V0Config
    pos_emb = RoPE_V0(RoPE_V0Config())
    input = torch.randn(4, 10, 1024)
    output = transformer(input, pos_emb)
    print(output.shape)
