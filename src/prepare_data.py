import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.pinyin_vocab import PinyinTokenizer


def read_records(args):
    if args.manifest:
        base = Path(args.manifest).resolve().parent
        with open(args.manifest, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                record["audio"] = str(base / record["audio"])
                if "reference" in record:
                    record["reference"] = str(base / record["reference"])
                yield record
    elif args.bznsyp:
        base = Path(args.bznsyp)
        lines = (base / "ProsodyLabeling/000001-010000.txt").read_text().splitlines()
        for line in lines[::2]:
            name, text = line.split("\t", 1)
            yield {"id": name.strip(), "text": text, "audio": str(base / "Wave" / f"{name.strip()}.wav")}
    else:
        base = Path(args.root)
        for filelist in args.wenet_list:
            with open(filelist, encoding="utf-8") as f:
                for line in f:
                    name, audio, label = line.strip().split()
                    first = (base / label).read_text().splitlines()[0]
                    text = first.split("\t", 1)[1]
                    yield {"id": name, "text": text, "audio": str(base / audio)}


def main():
    parser = argparse.ArgumentParser(description="整理原始音频/文本清单；不提取特征，不使用数据库")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="JSONL：id, text, audio，可选 group（录音来源/说话人分组）")
    source.add_argument("--bznsyp")
    source.add_argument("--wenet-list", nargs="+")
    parser.add_argument("--root", default=".", help="WenetSpeech4TTS 解压根目录")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--val-percent", type=int, default=2)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"不覆盖已有清单：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = PinyinTokenizer()
    counts, rejected = {"train": 0, "val": 0}, 0
    seen = set()
    with open(output, "w", encoding="utf-8") as target, open(str(output) + ".rejected.jsonl", "w", encoding="utf-8") as errors:
        for index, record in enumerate(tqdm(read_records(args))):
            if args.limit and index >= args.limit:
                break
            try:
                phones = [tokenizer.bos] + tokenizer.encode(record["text"]) + [tokenizer.eos]
                info = sf.info(record["audio"])
                # 只读音频头估算长度，留少量 codec 边界余量，不裁掉目标音频。
                if info.duration < 0.1 or len(phones) + int(info.duration * 75) + 8 > args.max_length:
                    raise ValueError("超过总序列长度，整句过滤，不裁音频后保留完整文本")
                # 有可靠 group 时按来源划分；否则按句子划分，不能宣称是未见说话人测试。
                key = str(record.get("group", record["id"]))
                split = record.get("split", "val" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100 < args.val_percent else "train")
                if split not in counts or str(record["id"]) in seen:
                    raise ValueError("无效 split 或重复样本 ID")
                seen.add(str(record["id"]))
                record["split"] = split
                for field in ("audio", "reference"):
                    if field in record:
                        record[field] = os.path.relpath(Path(record[field]).resolve(), output.resolve().parent)
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[split] += 1
            except (ValueError, RuntimeError, OSError) as error:
                rejected += 1
                errors.write(json.dumps({"id": record["id"], "error": str(error)}, ensure_ascii=False) + "\n")
    print(f"清单：{output}，{counts}，拒绝：{rejected}")
    if not sum(counts.values()):
        raise RuntimeError("没有有效样本，检查 rejected.jsonl")


if __name__ == "__main__":
    main()
