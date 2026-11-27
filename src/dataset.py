"""沿用在线取样：读取音频/文本，当场提取 codec tokens 和 speaker condition。

JSONL 清单仍可用。传入 WenetSpeech4TTS 根目录时，加载 Premium 与 Basic。
这两个子集和 Hugging Face 的 split ``train.Premium`` / ``train.Basic`` 一样，只读取各自目录对应的分片。
``Basic_filelist.lst`` 是累计清单，还含 Standard，这里不拿它当样本列表。
训练使用 prepare_wenet 写出的 flac 分片清单，清理原包后仍按 MD5 清单发现分片。
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from src.codec import AudioCodec, SpeakerEncoder, CODEC_CONFIG, CODEC_CKPT, SPEAKER_CKPT, file_hash
from src.pinyin_vocab import PinyinTokenizer
from src.prepare_wenet import archive_plan

PARTS_DIR = Path(__file__).resolve().parent.parent / "data" / "wenet_parts"
WENET_SUBSETS = ("Premium", "Basic")


def _read_jsonl(path):
    path = Path(path)
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            audio = Path(item["audio"])
            item["audio"] = str(audio if audio.is_absolute() else path.parent / audio)
            if "reference" in item:
                reference = Path(item["reference"])
                item["reference"] = str(reference if reference.is_absolute() else path.parent / reference)
            samples.append(item)
    return samples


def load_wenet_parts(root, subsets=WENET_SUBSETS, parts_dir=PARTS_DIR):
    """按子集顺序读取已准备好的分片清单。缺分片时直接失败，避免悄悄少训 Basic。"""
    root, parts_dir = Path(root), Path(parts_dir)
    planned = []
    for subset in subsets:
        for archive, _ in archive_plan(root, (subset,)):
            name = archive.name.removesuffix(".tar.gz")
            planned.append((subset, parts_dir / f"{name}.jsonl", name))
    samples, parts, seen = [], [], set()
    for subset, part, name in planned:
        extracted = root / subset / name
        if (extracted / "wavs").is_dir():
            records = []
            for label in sorted((extracted / "txts").glob("*.txt")):
                text = label.read_text(encoding="utf-8").splitlines()[0].split("\t", 1)[1]
                group = label.stem.split("_S", 1)[0]
                split = "val" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100 < 2 else "train"
                records.append({"id": label.stem, "text": text, "audio": str(extracted / "wavs" / (label.stem + ".wav")), "group": group, "split": split})
            if (root / subset / (name + ".tar.gz")).exists():
                raise RuntimeError(f"分片还在解压：{name}")
        elif part.is_file() and json.loads(part.with_suffix(".stats.json").read_text()).get("verified"):
            parts.append(part)
            records = _read_jsonl(part)
        else:
            raise FileNotFoundError(f"分片尚未解压：{name}")
        for item in records:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            item["subset"] = subset
            samples.append(item)
    if not samples:
        raise RuntimeError(f"WenetSpeech4TTS 清单为空：{root}")
    digest = hashlib.sha256()
    for item in samples:
        digest.update((item["id"] + item["text"] + item["audio"]).encode())
    return samples, digest.hexdigest()


class TTSDataset(torch.utils.data.Dataset):
    def __init__(self, path, split="train", device="cuda:0", max_length=2048, subsets=WENET_SUBSETS):
        path = Path(path).expanduser().resolve()
        extra = {}
        if path.is_dir():
            self.samples, manifest_sha = load_wenet_parts(path, subsets)
            extra = {"data_root": str(path), "subsets": list(subsets)}
        elif path.is_file():
            self.samples = _read_jsonl(path)
            manifest_sha = file_hash(path)
        else:
            raise FileNotFoundError(f"找不到数据清单或 WenetSpeech4TTS 目录：{path}")
        self.indices = [i for i, item in enumerate(self.samples) if item["split"] == split]
        self.max_length = max_length
        self.tokenizer = PinyinTokenizer()
        # codec 冻结并保持 eval；train/val 共用前端，避免重复占显存。
        self.codec = AudioCodec(device)
        self.speaker = SpeakerEncoder()
        self.metadata = {"version": 2, "mode": "online", "frontend": "pypinyin+cn2an-v1",
                         "manifest_sha256": manifest_sha, "max_length": max_length,
                         "tokenizer": self.tokenizer.state_dict(),
                         "codec_sha256": file_hash(CODEC_CKPT),
                         "codec_config_sha256": file_hash(CODEC_CONFIG),
                         "speaker_sha256": file_hash(SPEAKER_CKPT), **extra}

    def subset(self, split):
        dataset = copy.copy(self)
        dataset.indices = [i for i, item in enumerate(self.samples) if item["split"] == split]
        return dataset

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("在线 codec 提取请使用 num_workers=0")
        item = self.samples[self.indices[index]]
        phone = [self.tokenizer.bos] + self.tokenizer.encode(item["text"]) + [self.tokenizer.eos]
        audio = self.codec.encode(item["audio"])
        if len(phone) + len(audio) + 3 > self.max_length:
            raise ValueError(f"样本 {item['id']} 超长，请在准备 manifest 时过滤")
        speaker = self.speaker.encode(item.get("reference", item["audio"]))
        return {"id": item["id"], "text": item["text"], "audio_path": item["audio"],
                "phone_token": torch.tensor(phone, dtype=torch.long),
                "audio_token": audio, "speaker_embedding": speaker}


def collate_fn(batch):
    return {key: torch.stack([x[key] for x in batch]) if key == "speaker_embedding"
            else [x[key] for x in batch] for key in batch[0]}



if __name__ == "__main__":
    dataset = TTSDataset("~/data/TTS/WenetSpeech4TTS", device="cuda:0")
    ho = dataset[0]
    import ipdb; ipdb.set_trace()
