from torch.nn.functional import scaled_dot_product_attention

import torch
from src.ho_model.utils.config import AttentionConfig
from src.ho_model.utils.pos import RoPE_V0


def calculate_attn_scores(
    q: torch.Tensor, 
    k: torch.Tensor, 
    v: torch.Tensor, 
    attn_mask: torch.Tensor|None = None
) -> torch.Tensor:
    head_dim = v.shape[-1]
    scale_factor = 1 / (head_dim ** 0.5)
    attn_scores = q @ k.transpose(-2, -1)
    
    # mask在softmax之前执行，用来屏蔽注意力
    if attn_mask is not None:
        attn_scores = attn_scores.masked_fill(attn_mask == 0, float("-inf"))
    
    attn_scores = torch.softmax(attn_scores * scale_factor, dim=-1)
    output = attn_scores @ v
    
    return output
    



class TraditionalAttention(torch.nn.Module):
    def __init__(self, 
        config: AttentionConfig,
        use_sdpa: bool = False
    ):
        super().__init__()
        
        self.head_num = config.head_num
        self.head_dim = config.head_dim
        self.input_dim = config.in_dim
        self.embed_dim = self.head_num * self.head_dim
        if use_sdpa:
            self.attn_func = scaled_dot_product_attention
        else:
            self.attn_func = calculate_attn_scores
        
        # 这里的qkv分开写，方便后来的其他的attention实现
        self.q = torch.nn.Linear(self.input_dim, self.embed_dim, bias=False)
        self.k = torch.nn.Linear(self.input_dim, self.embed_dim, bias=False)
        self.v = torch.nn.Linear(self.input_dim, self.embed_dim, bias=False)
        self.o = torch.nn.Linear(self.embed_dim, self.input_dim, bias=False)
        
        self.q_norm = torch.nn.RMSNorm(self.head_dim)
        self.k_norm = torch.nn.RMSNorm(self.head_dim)
    
    
    def forward(
        self,
        inp: torch.Tensor,
        pos_emb: RoPE_V0,
        attn_mask: torch.Tensor|None = None,
    ):
        assert inp.ndim == 3, "input should be of shape (batch_size, seq_len, embed_dim)"
        if attn_mask is not None:
            assert attn_mask.shape[-1] == inp.shape[1], "attention mask should have the same length as input"
        
        # (batch_size, seq_len, embed_dim)
        q = self.q(inp)
        k = self.k(inp)
        v = self.v(inp)
        # RoPE 约定 (B, L, head, dim)，先旋转再转成 SDPA 的 (B, head, L, dim)
        q = q.view(inp.shape[0], inp.shape[1], self.head_num, self.head_dim)
        k = k.view(inp.shape[0], inp.shape[1], self.head_num, self.head_dim)
        v = v.view(inp.shape[0], inp.shape[1], self.head_num, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = pos_emb(q)
        k = pos_emb(k)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        
        # 注意力的计算有多种方式哦
        attn_score = self.attn_func(q, k, v, attn_mask=attn_mask)
        
        attn_score = attn_score.transpose(1, 2).contiguous().view(
            inp.shape[0], inp.shape[1], self.embed_dim
        )
        output = self.o(attn_score)
        return output
        







if __name__ == "__main__":
    config = AttentionConfig()
    attention = TraditionalAttention(config)
    from src.ho_model.utils.config import RoPE_V0Config
    pos_emb = RoPE_V0(RoPE_V0Config())
    input = torch.randn(4, 10, 1024)
    causal_mask = torch.tril(torch.ones(10, 10), diagonal=0)
    attn_scores = attention(input, pos_emb, causal_mask)
    print(attn_scores.shape)







# # 测试手写的attention和SDPA的差异
# # 看起来不是很大
# if __name__ == "__main__":
#     q = torch.randn(1, 10, 16, 128)
#     k = torch.randn(1, 10, 16, 128)
#     v = torch.randn(1, 10, 16, 128)
#     attn_scores = calculate_attn_scores(q, k, v)
#     attn_scores_2 = scaled_dot_product_attention(q, k, v)
#     print(attn_scores.shape)
#     print(attn_scores_2.shape)
#     # SDPA 走融合内核，和手写 matmul+softmax 在 float32 下常有 ~1e-6 误差；
#     # allclose 默认 atol=1e-8，会误报 False
#     print((attn_scores - attn_scores_2).abs().max())
#     print(torch.allclose(attn_scores, attn_scores_2, atol=1e-5))
