import torch
from typing import Any



def collect_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    B = len(batch)
    input_ids = [sample["input_ids"] for sample in batch]
    input_lens = [sample["input_len"] for sample in batch]
    max_len = max(input_lens)
    input_ids = [sample["input_ids"] + [0] * (max_len - len(sample["input_ids"])) for sample in batch]
    input_ids = torch.tensor(input_ids)
    
    labels = [sample["labels"] for sample in batch]
    labels = [sample["labels"] + [-100] * (max_len - len(sample["labels"])) for sample in batch]
    labels = torch.tensor(labels)
    
    # 创建的下三角causal mask
    # 但是没有考虑batch维度，可能他自己能广播？
    attention_mask = torch.tril(torch.ones(max_len, max_len), diagonal=0)

    return {
        "input_ids": input_ids,
        "input_lens": input_lens,
        "attention_mask": attention_mask,
        "labels": labels,
    }