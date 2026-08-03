import torch
from transformers import GPT2Model, GPT2Config

model = GPT2Model(GPT2Config())
inputs_embeds = torch.randn(1, 10, model.config.n_embd)

# 设置随机种子确保一致性
torch.manual_seed(42)
out1 = model(inputs_embeds=inputs_embeds)

torch.manual_seed(42)
mask = torch.ones(1, 10, dtype=torch.long)
out2 = model(inputs_embeds=inputs_embeds, attention_mask=mask)

# 检查差异
diff = torch.abs(out1.last_hidden_state - out2.last_hidden_state)
print(f"最大差异: {diff.max().item()}")
print(f"平均差异: {diff.mean().item()}")
print(f"相对差异: {diff.max().item() / out1.last_hidden_state.abs().max().item()}")

# 检查是否在数值精度范围内
print(f"是否在精度范围内: {torch.allclose(out1.last_hidden_state, out2.last_hidden_state, atol=1e-6)}")
print(f"是否在精度范围内: {torch.allclose(out1.last_hidden_state, out2.last_hidden_state, atol=1e-5)}")

# 检查模型参数是否一致
print(f"模型参数是否一致: {torch.allclose(out1.last_hidden_state, out2.last_hidden_state, rtol=1e-4, atol=1e-4)}")

# 测试不同的 mask 类型
print("\n=== 测试不同的 mask 类型 ===")
torch.manual_seed(42)
mask_bool = torch.ones(1, 10, dtype=torch.bool)
out3 = model(inputs_embeds=inputs_embeds, attention_mask=mask_bool)
print(f"bool mask vs 无mask: {torch.allclose(out1.last_hidden_state, out3.last_hidden_state)}")

torch.manual_seed(42)
mask_float = torch.ones(1, 10, dtype=torch.float)
out4 = model(inputs_embeds=inputs_embeds, attention_mask=mask_float)
print(f"float mask vs 无mask: {torch.allclose(out1.last_hidden_state, out4.last_hidden_state)}")

# 检查 hidden_states 是否一致
print(f"out1 vs out3: {torch.allclose(out1.last_hidden_state, out3.last_hidden_state)}")
print(f"out2 vs out3: {torch.allclose(out2.last_hidden_state, out3.last_hidden_state)}")
print(f"out2 vs out4: {torch.allclose(out2.last_hidden_state, out4.last_hidden_state)}")