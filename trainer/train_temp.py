import torch
from indextts.gpt.model import UnifiedVoice
from omegaconf import OmegaConf

cfg_path = "checkpoints/config.yaml"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
model = UnifiedVoice(**OmegaConf.load(cfg_path).gpt).to(device)
torch.manual_seed(42)


# 构造 batch_size=1 的输入
speech_conditioning_latent = torch.randn(1, 100, 634).to(device)
text_inputs = torch.randint(0, model.number_text_tokens, (1, 10)).to(device)
text_lengths = torch.tensor([10]).to(device)
mel_codes = torch.randint(0, model.number_mel_codes, (1, 20)).to(device)
wav_lengths = torch.tensor([20 * model.mel_length_compression]).to(device)

# 调用 forward
torch.manual_seed(42)
loss_text, loss_mel, mel_logits = model.forward(
    speech_conditioning_latent, text_inputs, text_lengths, mel_codes, wav_lengths, cond_mel_lengths=torch.tensor([20]).to(device)
)

# 调用 forward_one
torch.manual_seed(42)
loss_text_one, loss_mel_one, mel_logits_one = model.forward_one(
    speech_conditioning_latent, text_inputs, text_lengths, mel_codes, wav_lengths, cond_mel_lengths=torch.tensor([20]).to(device)
)   

# 比较损失
print(torch.allclose(loss_text, loss_text_one))  # 应为 True
print(torch.allclose(loss_mel, loss_mel_one))    # 应为 True
print(torch.allclose(mel_logits, mel_logits_one))    # 应为 True