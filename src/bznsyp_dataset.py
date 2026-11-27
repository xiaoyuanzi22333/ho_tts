"""标贝单人语料：每条音频缓存一次特征，训练时随机换另一条音色参考。"""
import copy
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from src.cached_dataset import TokenizerState, pack_codes, unpack_codes


class BZNSYPDataset(torch.utils.data.Dataset):
    def __init__(self, path, split="train", max_length=2048, **_):
        self.root = Path(path).expanduser().resolve()
        folder = self.root / "features"
        config = folder / "cache.json"
        if not config.exists():
            raise FileNotFoundError(f"请先运行 python -m src.bznsyp_dataset --root {self.root}")
        info = json.loads(config.read_text())
        if info["version"] != 1 or info["max_length"] != max_length:
            raise ValueError("缓存版本或最大序列长度与训练配置不一致")
        self.tokenizer = TokenizerState(info["tokenizer"])
        self.samples = [json.loads(line) for line in (folder / "index.jsonl").open()]
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            self.features = {key: data[key] for key in data.files}
        self.train_indices = [i for i, item in enumerate(self.samples) if item["split"] == "train"]
        self.train_positions = {i: pos for pos, i in enumerate(self.train_indices)}
        if len(self.train_indices) < 2 or self.features["speaker"].shape != (len(self.samples), 192):
            raise ValueError("训练样本不足或 speaker 缓存形状错误")
        self.indices = [i for i, item in enumerate(self.samples) if item["split"] == split]
        digest = hashlib.sha256(config.read_bytes() + (folder / "index.jsonl").read_bytes())
        actual = hashlib.sha256((folder / "features.npz").read_bytes()).hexdigest()
        if actual != info["features_sha256"]:
            raise ValueError("features.npz 校验失败")
        self.metadata = {**info["preprocessing"], "mode": "bznsyp_cached", "manifest_sha256": digest.hexdigest()}
        self.split = split

    def subset(self, split):
        result = copy.copy(self)
        result.split = split
        result.indices = [i for i, item in enumerate(self.samples) if item["split"] == split]
        return result

    def __len__(self):
        return len(self.indices)

    def _reference(self, target):
        if self.split == "train":
            # 在少一个位置的区间采样，再跳过目标位置，保证两条录音不同。
            pos = self.train_positions[target]
            choice = torch.randint(len(self.train_indices) - 1, ()).item()
            choice += choice >= pos
        else:
            # 验证只用训练集的参考音频，并固定配对，避免验证指标随参考变化。
            choice = int(hashlib.sha256(self.samples[target]["id"].encode()).hexdigest()[:16], 16) % len(self.train_indices)
        return self.train_indices[choice]

    def __getitem__(self, index):
        row = self.indices[index]
        item, data = self.samples[row], self.features
        start, end = data["audio_offsets"][row:row + 2]
        codes = unpack_codes(data["audio"][int(start):int(end)], int(data["audio_lengths"][row]))
        start, end = data["text_offsets"][row:row + 2]
        phone = data["text"][int(start):int(end)]
        speaker = data["speaker"][self._reference(row)]
        return {"id": item["id"], "text": item["text"], "audio_path": str(self.root / "Wave" / (item["id"] + ".wav")),
                "phone_token": torch.from_numpy(phone.astype(np.int64)),
                "audio_token": torch.from_numpy(codes.astype(np.int64)),
                "speaker_embedding": torch.from_numpy(speaker.astype(np.float32))}


def prepare(args):
    # Dataset 的训练读取不导入或加载这两个冻结前端。
    import io
    import math
    from concurrent.futures import ThreadPoolExecutor
    from functools import lru_cache
    from itertools import islice
    import soundfile as sf
    import torchaudio
    import torch.nn.functional as F
    from src.codec import AudioCodec, SpeakerEncoder, CODEC_CKPT, CODEC_CONFIG, SPEAKER_CKPT, file_hash
    from src.pinyin_vocab import PinyinTokenizer

    root = Path(args.root).expanduser().resolve()
    folder = root / "features"
    folder.mkdir(exist_ok=True)
    if (folder / "cache.json").exists():
        raise FileExistsError("已有缓存，使用新目录进行新的准备或测试")
    label = root / "ProsodyLabeling/000001-010000.txt"
    records = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"^(\d{6})\s+(.+)", line)
        if match:
            name, text = match.groups()
            text = re.sub(r"#[1-4]", "", text).strip()
            split = "val" if int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 100 < 2 else "train"
            records.append({"id": name, "text": text, "split": split})
    if len({x["id"] for x in records}) != len(records):
        raise ValueError("标注中存在重复 ID")
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise ValueError("没有读到标贝标注")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    codec, speaker, tokenizer = AudioCodec(args.device), SpeakerEncoder(), PinyinTokenizer()

    @lru_cache(maxsize=8)
    def resampler(rate, target):
        return torchaudio.transforms.Resample(rate, target)

    def load(item):
        try:
            raw = (root / "Wave" / (item["id"] + ".wav")).read_bytes()
            wav, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            wav = torch.from_numpy(wav.mean(axis=1)).unsqueeze(0)
            if not wav.numel() or not torch.isfinite(wav).all() or wav.abs().max() < 1e-5:
                raise ValueError("空音频或全静音")
            phone = [tokenizer.bos] + tokenizer.encode(item["text"]) + [tokenizer.eos]
            if len(phone) + math.ceil(wav.numel() / rate * 75) + 3 > args.max_length:
                raise ValueError("序列超长，保留完整句子并跳过")
            reference = resampler(rate, 16000)(wav) if rate != 16000 else wav
            embedding = F.normalize(speaker.encode_waveform(reference), dim=0).numpy()
            target = resampler(rate, 24000)(wav) if rate != 24000 else wav
            return {**item, "audio_sha256": hashlib.sha256(raw).hexdigest()}, target, phone, embedding
        except (ValueError, RuntimeError, OSError) as error:
            return {"id": item["id"], "error": str(error)}

    audio, text, embeddings, index, rejected = [], [], [], [], []
    audio_offsets, text_offsets, audio_lengths = [0], [0], []
    with ThreadPoolExecutor(args.workers) as pool:
        pending = iter(pool.map(load, records))
        for offset in range(0, len(records), args.batch_size * 4):
            ready = []
            for item in islice(pending, args.batch_size * 4):
                if isinstance(item, dict):
                    rejected.append(item)
                else:
                    ready.append(item)
            ready.sort(key=lambda x: x[1].numel())
            for start in range(0, len(ready), args.batch_size):
                batch = ready[start:start + args.batch_size]
                tokens = codec.encode_batch([x[1] for x in batch])
                for (record, _, phone, embedding), codes in zip(batch, tokens):
                    if not len(codes) or len(phone) + len(codes) + 3 > args.max_length:
                        rejected.append({"id": record["id"], "error": "空或超长序列"})
                        continue
                    packed = pack_codes(codes.numpy())
                    audio.append(packed);text.append(np.asarray(phone, dtype="<u2"));embeddings.append(embedding)
                    audio_offsets.append(audio_offsets[-1] + len(packed))
                    text_offsets.append(text_offsets[-1] + len(phone))
                    audio_lengths.append(len(codes));index.append(record)
            print(f"{min(offset + args.batch_size * 4, len(records))}/{len(records)}, accepted={len(index)}, rejected={len(rejected)}", flush=True)
    if not index or not all(any(x["split"] == s for x in index) for s in ("train", "val")):
        raise ValueError("缓存训练集或验证集为空")
    temporary = folder / "features.tmp.npz"
    np.savez(temporary, audio=np.concatenate(audio), text=np.concatenate(text), speaker=np.asarray(embeddings, dtype="<f2"),
             audio_offsets=np.asarray(audio_offsets, dtype=np.uint32), text_offsets=np.asarray(text_offsets, dtype=np.uint32),
             audio_lengths=np.asarray(audio_lengths, dtype=np.uint16))
    temporary.replace(folder / "features.npz")
    (folder / "index.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in index))
    (folder / "rejected.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rejected))
    info = {"version": 1, "max_length": args.max_length, "count": len(index), "tokenizer": tokenizer.state_dict(),
            "features_sha256": file_hash(folder / "features.npz"), "label_sha256": file_hash(label),
            "preprocessing": {"version": 2, "frontend": "pypinyin+cn2an-v1", "max_length": args.max_length,
                "codec_sha256": file_hash(CODEC_CKPT), "codec_config_sha256": file_hash(CODEC_CONFIG),
                "speaker_sha256": file_hash(SPEAKER_CKPT), "codec_compute": "fp32", "reference_policy": "random-other-train-v1"}}
    temporary = folder / "cache.json.tmp"
    temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2));temporary.replace(folder / "cache.json")
    print("BZNSYP_CACHE_READY", len(index), "samples; bytes", sum(p.stat().st_size for p in folder.iterdir()), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1 or args.limit < 0:
        parser.error("batch-size/workers 必须为正数，limit 不能为负数")
    prepare(args)
