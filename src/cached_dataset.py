"""只读取离线缓存，不加载音频、codec 或 speaker encoder。"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def pack_codes(codes):
    codes = np.asarray(codes, dtype=np.uint16)
    if codes.size and codes.max() >= 4096:
        raise ValueError("12-bit cache only supports codes 0..4095")
    if len(codes) % 2:
        codes = np.pad(codes, (0, 1))
    a, b = codes[::2], codes[1::2]
    return np.stack((a & 255, (a >> 8) | ((b & 15) << 4), b >> 4), axis=1).astype(np.uint8).ravel()


def unpack_codes(data, length):
    x = np.asarray(data).reshape(-1, 3).astype(np.uint16)
    return np.stack((x[:, 0] | ((x[:, 1] & 15) << 8), (x[:, 1] >> 4) | (x[:, 2] << 4)), axis=1).ravel()[:length]


class TokenizerState:
    def __init__(self, state):
        self.state = state

    def __len__(self):
        return len(self.state["tokens"])

    def state_dict(self):
        return self.state


class CachedTTSDataset(torch.utils.data.Dataset):
    def __init__(self, path, split="train", max_length=2048, **_):
        self.root = Path(path).expanduser().resolve()
        config = self.root / "cache.json"
        info = json.loads(config.read_text())
        if info["version"] != 1 or info["max_length"] != max_length:
            raise ValueError("缓存版本或最大序列长度与训练配置不一致")
        self.tokenizer = TokenizerState(info["tokenizer"])
        self.samples = []
        digest = hashlib.sha256(config.read_bytes())
        for shard in info["shards"]:
            index = self.root / shard / "index.jsonl"
            with index.open("rb") as source:
                for line in source:
                    digest.update(line)
                    item = json.loads(line)
                    item["shard"] = shard
                    self.samples.append(item)
        self.indices = [i for i, item in enumerate(self.samples) if item["split"] == split]
        self.metadata = {**info["preprocessing"], "mode": "cached", "manifest_sha256": digest.hexdigest()}
        self._maps = {}

    def subset(self, split):
        result = copy.copy(self)
        result.indices = [i for i, item in enumerate(self.samples) if item["split"] == split]
        return result

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_maps"] = {}
        return state

    def __getitem__(self, index):
        item = self.samples[self.indices[index]]
        shard = item["shard"]
        if shard not in self._maps:
            if len(self._maps) >= 16:
                self._maps.pop(next(iter(self._maps)))
            folder = self.root / shard
            self._maps[shard] = (np.memmap(folder / "audio.bin", mode="r", dtype=np.uint8),
                                 np.memmap(folder / "text.bin", mode="r", dtype="<u2"),
                                 np.memmap(folder / "speaker.bin", mode="r", dtype="<f2"))
        audio, text, speaker = self._maps[shard]
        start, count = item["ao"], item["an"]
        codes = unpack_codes(audio[start:start + ((count + 1) // 2) * 3], count)
        phone = text[item["to"]:item["to"] + item["tn"]]
        embedding = speaker[item["row"] * 192:(item["row"] + 1) * 192]
        return {"id": item["id"], "text": item["text"], "audio_path": item["source"],
                "phone_token": torch.from_numpy(phone.astype(np.int64)),
                "audio_token": torch.from_numpy(codes.astype(np.int64)),
                "speaker_embedding": torch.from_numpy(embedding.astype(np.float32))}


def collate_fn(batch):
    return {key: torch.stack([x[key] for x in batch]) if key == "speaker_embedding"
            else [x[key] for x in batch] for key in batch[0]}
