import torch

# 用来替代掉原本的FFN
class SwiGLU(torch.nn.Module):
    def __init__(self, in_dim: int, hid_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.in_proj = torch.nn.Linear(in_dim, hid_dim, bias=False)
        self.gate_proj = torch.nn.Linear(in_dim, hid_dim, bias=False)
        self.out_proj = torch.nn.Linear(hid_dim, in_dim, bias=False)
        self.act_func = torch.nn.SiLU()
        
    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        swish_out = self.act_func(self.in_proj(inp))
        gate_out = self.gate_proj(inp)
        out = swish_out * gate_out
        out = self.out_proj(out)
        return out


if __name__ == "__main__":
    inp = torch.randn(1, 10, 512)
    ffn = SwiGLU(512, 2048)
    out = ffn(inp)
    print(out.shape)
