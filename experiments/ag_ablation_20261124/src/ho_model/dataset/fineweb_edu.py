from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator

import pyarrow.parquet as pq
from torch.utils.data import IterableDataset
from src.hf_model.tokenizer import get_tokenizer

DEFAULT_DATA_DIR = Path("data/fineweb-edu-10BT/sample/10BT")


class FineWebEduDataset(IterableDataset):
    """Stream FineWeb-Edu parquet shards without loading everything into memory."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        columns: list[str] | None = None, # 要读取的列
        batch_size: int = 1024, # 内存里一次提前读取的样本数量
        transform: Callable[[dict[str, Any]], Any] | None = None, # 对样本进行transform
        filter_fn: Callable[[dict[str, Any]], bool] | None = None, # 对样本进行filter
        max_length: int | None = None, # 最大长度
        
        
        ddp_enabled: bool = False,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        self.data_dir = Path(data_dir)
        self.columns = columns
        self.batch_size = batch_size
        self.transform = transform
        self.filter_fn = filter_fn
        self.max_length = max_length
        self.files = sorted(self.data_dir.glob("*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"No parquet files under {self.data_dir}")
        if ddp_enabled:
            self.files = self.files[local_rank::world_size]
        self.tokenizer = get_tokenizer()
    
    
    def __len__(self) -> int:
        cu_len = 0
        for file in self.files:
            pf = pq.ParquetFile(file)
            cu_len += pf.metadata.num_rows
        return cu_len
    
    

    def __iter__(self) -> Iterator[Any]:
        yielded = 0
        for path in self.files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(
                batch_size=self.batch_size, columns=self.columns
            ):
                for row in batch.to_pylist():
                    if self.filter_fn is not None and not self.filter_fn(row):
                        continue
                    sample = self.transform(row) if self.transform else row
                    encoded_text = self.tokenizer.encode(sample["text"])
                    if len(encoded_text) > self.max_length:
                        encoded_text = encoded_text[:self.max_length]
                    sample["input_ids"] = [self.tokenizer.bos_token_id] + encoded_text
                    sample["input_len"] = len(sample["input_ids"])
                    # 这里label要shift一个位置
                    sample['labels'] = encoded_text + [self.tokenizer.eos_token_id]
                    yield sample


# 测试单dataset的工作
if __name__ == "__main__":
    ds = FineWebEduDataset(
        columns=["text", "score", "token_count"],
        max_length=2048,
    )
    for i, sample in enumerate(ds):
        preview = sample["text"][:120].replace("\n", " ")
        print(
            f"[{i}] score={sample['score']:.2f} "
            f"tokens={sample['token_count']} | {preview}..."
        )
        if i >= 3:
            break


# # 测试在dataloader里batch之后的效果
# if __name__ == "__main__":
#     ds = FineWebEduDataset(
#         columns=["text", "score", "token_count"],
#     )
#     from torch.utils.data import DataLoader
#     from src.ho_model.dataset.utils import collect_fn
#     dataloader = DataLoader(ds, batch_size=4, collate_fn=collect_fn)
#     for batch in dataloader:
#         print(batch)
#         import ipdb; ipdb.set_trace()