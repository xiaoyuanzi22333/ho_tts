"""按完整句切分并离线提取特征；只记录切片区间，不另存音频。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from functools import partial, lru_cache
from itertools import islice
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
import torch
import torchaudio
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.codec import AudioCodec, SpeakerEncoder, CODEC_CONFIG, CODEC_CKPT, SPEAKER_CKPT, file_hash
from src.dataset import load_wenet_parts
from src.pinyin_vocab import PinyinTokenizer
from src.cached_dataset import pack_codes


def sentence_split(text, timestamps, duration, min_reference=2.0, min_target=2.0):
    whole = {"mode": "whole_short", "target": [0.0, duration], "reference": [0.0, duration], "text": text}
    if duration < 6:
        return whole
    units = list(re.finditer(r"[a-zA-Z]+(?:'[a-zA-Z]+)*|\d+(?:\.\d+)?|[^\W_]", text))
    if (len(units) != len(timestamps) or not units
            or any(len(t) != 2 or t[0] < 0 or t[1] < t[0] for t in timestamps)
            or timestamps[-1][1] / 1000 > duration + 0.15
            or any(a[0] > b[0] for a, b in zip(timestamps, timestamps[1:]))):
        return {**whole, "mode": "whole_bad_alignment"}
    candidates = []
    for boundary in re.finditer(r"[。！？!?]+|(?<!\d)\.(?!\d)", text):
        pos = boundary.end()
        while pos < len(text) and text[pos] in '”’"」』':
            pos += 1
        before = [i for i, unit in enumerate(units) if unit.end() <= pos]
        if not before or before[-1] == len(units) - 1:
            continue
        k = before[-1]
        left_end, right_start = timestamps[k][1] / 1000, timestamps[k + 1][0] / 1000
        if right_start < left_end:
            continue
        cut = (left_end + right_start) / 2
        left, right = text[:pos].strip(), text[pos:].strip()
        if not left or not right:
            continue
        if cut >= duration - cut:
            target, reference, target_text = [0.0, cut], [cut, duration], left
        else:
            target, reference, target_text = [cut, duration], [0.0, cut], right
        ref_length = reference[1] - reference[0]
        if ref_length < min_reference or target[1] - target[0] < min_target:
            continue
        candidates.append((abs(ref_length - min(4.0, duration / 4)),
                           {"mode": "sentence", "target": target, "reference": reference, "text": target_text}))
    return min(candidates, key=lambda x: x[0])[1] if candidates else {**whole, "mode": "whole_no_sentence_boundary"}


def label_path(audio):
    audio = Path(audio)
    for path in (audio.parent / "txts" / (audio.stem + ".txt"),
                 audio.parent.parent / "txts" / (audio.stem + ".txt")):
        if path.is_file():
            return path
    raise FileNotFoundError(f"找不到原标注：{audio}")


@lru_cache(maxsize=8)
def resampler(rate, target):
    return torchaudio.transforms.Resample(rate, target)


def prepare_sample(item, root, tokenizer, speaker, max_length):
    try:
        lines = label_path(item["audio"]).read_text().splitlines()
        text = lines[0].split("\t", 1)[1].strip()
        wav, rate = torchaudio.load(item["audio"])
        wav = wav.mean(0, keepdim=True)
        if not torch.isfinite(wav).all():
            raise ValueError("音频包含非有限值")
        plan = sentence_split(text, json.loads(lines[1]), wav.shape[-1] / rate)
        phone = [tokenizer.bos] + tokenizer.encode(plan["text"]) + [tokenizer.eos]
        if len(phone) + (plan["target"][1] - plan["target"][0]) * 75 + 5 > max_length:
            raise ValueError("目标序列超长")
        def crop(interval, sr):
            cut = wav[:, round(interval[0] * rate):round(interval[1] * rate)]
            return resampler(rate, sr)(cut) if rate != sr else cut
        embedding = F.normalize(speaker.encode_waveform(crop(plan["reference"], 16000)), dim=0).numpy()
        if not np.isfinite(embedding).all():
            raise ValueError("音色向量非有限值")
        record = {"id": item["id"], "text": plan["text"], "source": str(Path(item["audio"]).relative_to(root)),
                  "split": item["split"], "group": item["group"],
                  "cut": {key: value for key, value in plan.items() if key != "text"}}
        return record, crop(plan["target"], 24000), phone, embedding
    except (ValueError, RuntimeError, OSError, IndexError, TypeError, KeyError) as error:
        return {"id": item["id"], "error": str(error)}


def extract_shard(args, start, chunk, codec, prepare, pool):
    name = f"shard-{start // args.shard_size:06d}"
    folder = Path(args.output).expanduser().resolve() / name
    if folder.exists():
        return name, json.loads((folder / "stats.json").read_text())
    temporary = folder.with_suffix(".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    stats = {"accepted": 0, "rejected": 0, "modes": {}}
    with (temporary / "audio.bin").open("wb") as af, (temporary / "text.bin").open("wb") as tf, \
            (temporary / "speaker.bin").open("wb") as sf, (temporary / "index.jsonl").open("w", encoding="utf-8") as index, \
            (temporary / "rejected.jsonl").open("w", encoding="utf-8") as errors:
        # 小窗口排序减少 padding；CPU 并行准备下一批，GPU 一次编码多条。
        prepared = iter(pool.map(prepare, chunk))
        for offset in range(0, len(chunk), args.batch_size * 8):
            ready = []
            for item in islice(prepared, args.batch_size * 8):
                if isinstance(item, dict):
                    stats["rejected"] += 1
                    errors.write(json.dumps(item, ensure_ascii=False) + "\n")
                else:
                    ready.append(item)
            ready.sort(key=lambda item: item[1].numel())
            for first in range(0, len(ready), args.batch_size):
                batch = ready[first:first + args.batch_size]
                codes_batch = codec.encode_batch([item[1] for item in batch])
                for (record, _, phone, embedding), codes in zip(batch, codes_batch):
                    if not len(codes) or len(phone) + len(codes) + 3 > args.max_length:
                        stats["rejected"] += 1
                        errors.write(json.dumps({"id": record["id"], "error": "空或超长序列"}) + "\n")
                        continue
                    record.update(ao=af.tell(), an=len(codes), to=tf.tell() // 2, tn=len(phone), row=stats["accepted"])
                    af.write(pack_codes(codes.numpy()).tobytes())
                    tf.write(np.asarray(phone, dtype="<u2").tobytes())
                    sf.write(embedding.astype("<f2").tobytes())
                    index.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stats["accepted"] += 1
                    mode = record["cut"]["mode"]
                    stats["modes"][mode] = stats["modes"].get(mode, 0) + 1
            print(f"shard {name}: {min(offset + args.batch_size * 8, len(chunk))}/{len(chunk)} prepared", flush=True)
    (temporary / "stats.json").write_text(json.dumps(stats, indent=2))
    temporary.rename(folder)
    return name, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--subsets", nargs="+", default=["Premium", "Basic"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=8, help="CPU 预处理线程数")
    parser.add_argument("--batch-size", type=int, default=16, help="GPU codec batch size")
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    if args.workers < 1 or args.shard_size < 1 or args.limit < 0 or args.batch_size < 1:
        parser.error("workers、shard-size 必须为正数，limit 不能为负数")
    root, output = Path(args.root).expanduser().resolve(), Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print("Loading source metadata...", flush=True)
    samples, source_hash = load_wenet_parts(root, args.subsets)
    if args.limit:
        samples = samples[:args.limit]
    tokenizer = PinyinTokenizer()
    settings = {"version": 1, "max_length": args.max_length, "tokenizer": tokenizer.state_dict(),
                "source_hash": source_hash, "source_count": len(samples), "shard_size": args.shard_size,
                "split_policy": "sentence-only-ref2-target2-total6-v1",
                "preprocessing": {"version": 2, "frontend": "pypinyin+cn2an-v1", "max_length": args.max_length,
                                  "codec_sha256": file_hash(CODEC_CKPT), "codec_config_sha256": file_hash(CODEC_CONFIG),
                                  "speaker_sha256": file_hash(SPEAKER_CKPT), "codec_compute": "fp32"}}
    settings_path = output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("缓存参数或来源已改变，请使用新的 output")
    settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2))
    shards, total, modes = [], 0, {}
    started = time.monotonic()
    codec, speaker = AudioCodec(args.device), SpeakerEncoder()
    prepare = partial(prepare_sample, root=root, tokenizer=tokenizer, speaker=speaker, max_length=args.max_length)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(samples), args.shard_size):
            name, stats = extract_shard(args, start, samples[start:start + args.shard_size], codec, prepare, pool)
            if stats["accepted"]:
                shards.append(name)
            total += stats["accepted"]
            for mode, count in stats["modes"].items():
                modes[mode] = modes.get(mode, 0) + count
            print(f"{min(start + args.shard_size, len(samples))}/{len(samples)} source, {total} cached, {time.monotonic()-started:.1f}s, {modes}", flush=True)
    if not total:
        raise RuntimeError("没有有效缓存，请检查 rejected.jsonl")
    temporary = output / "cache.json.tmp"
    temporary.write_text(json.dumps({**settings, "shards": shards, "count": total, "modes": modes}, ensure_ascii=False, indent=2))
    temporary.replace(output / "cache.json")


if __name__ == "__main__":
    main()
