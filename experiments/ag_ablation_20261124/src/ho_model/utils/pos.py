from math import e
import torch
from src.ho_model.utils.config import RoPE_V0Config


class RoPE_V0(torch.nn.Module):
    def __init__(self, config: RoPE_V0Config):
        super().__init__()
        self.dim = config.dim
        self.base = config.base
        self.max_len = config.max_len
        
        rope_table = torch.zeros(self.max_len, self.dim, self.dim)
        for pos in range(self.max_len):
            for i in range(self.dim//2):
                rope_table[pos, 2*i, 2*i] = torch.cos(torch.tensor(pos / (self.base ** (2*i / self.dim))))
                rope_table[pos, 2*i, 2*i+1] = -torch.sin(torch.tensor(pos / (self.base ** (2*i / self.dim))))
                rope_table[pos, 2*i+1, 2*i] = torch.sin(torch.tensor(pos / (self.base ** (2*i / self.dim))))
                rope_table[pos, 2*i+1, 2*i+1] = torch.cos(torch.tensor(pos / (self.base ** (2*i / self.dim))))
        self.register_buffer("rope_table", rope_table)
    
    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        assert inp.ndim == 4, "Input must be of shape (B, L, num_heads, head_dim)"
        len = inp.shape[1]
        rope_table = self.rope_table[:len, :, :]
        output = inp @ rope_table
        return output


class RoPE_V1(torch.nn.Module):
    """与 V0 同一套 2×2 旋转公式，建表向量化。forward 接口与 V0 相同。"""

    def __init__(self, config: RoPE_V0Config):
        super().__init__()
        self.dim = config.dim
        self.base = config.base
        self.max_len = config.max_len

        pos = torch.arange(self.max_len, dtype=torch.float32)
        idx = torch.arange(self.dim // 2, dtype=torch.float32)
        angles = pos[:, None] / (self.base ** (2.0 * idx / self.dim))
        cos, sin = angles.cos(), angles.sin()
        rope_table = torch.zeros(self.max_len, self.dim, self.dim)
        even = torch.arange(0, self.dim, 2)
        rope_table[:, even, even] = cos
        rope_table[:, even, even + 1] = -sin
        rope_table[:, even + 1, even] = sin
        rope_table[:, even + 1, even + 1] = cos
        self.register_buffer("rope_table", rope_table)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        assert inp.ndim == 4, "Input must be of shape (B, L, num_heads, head_dim)"
        seq_len = inp.shape[1]
        rope_table = self.rope_table[:seq_len, :, :]
        return inp @ rope_table


if __name__ == "__main__":
    import time
    inp = torch.randn(4, 10, 16, 256).cuda()
    start_time = time.time()
    rope = RoPE_V0(256, 10000, 2048).cuda()
    end_time = time.time()
    print(f"Time taken to initialize RoPE: {end_time - start_time} seconds")
    start_time = time.time()
    out = rope(inp)
    end_time = time.time()
    print(f"Time taken to forward RoPE: {end_time - start_time} seconds")
    print(out.shape)
