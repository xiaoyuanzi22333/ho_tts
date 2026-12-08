"""本地 WenetSpeech4TTS：保留无损音频及原标注，生成 JSONL，可在校验后清理原包。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tarfile
import wave

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.pinyin_vocab import PinyinTokenizer


class HashReader:
    def __init__(self, file):
        self.file, self.digest = file, hashlib.md5()

    def read(self, size=-1):
        data = self.file.read(size)
        self.digest.update(data)
        return data


def archive_plan(root, subsets):
    jobs = []
    for subset in subsets:
        # 下载自带的 MD5 清单也是持久分片目录；原包清理后仍能发现全部分片。
        check = root / subset / f"{subset}_md5check.txt"
        if check.exists():
            entries = [(line.split()[1].lstrip("*"), line.split()[0])
                       for line in check.read_text().splitlines() if line.strip()]
        else:
            entries = [(p.name, None) for p in (root / subset).glob("*.tar.gz")]
        if not entries:
            raise FileNotFoundError(f"没有 {subset} 压缩包或 MD5 清单")
        for name, md5 in sorted(entries, key=lambda x: int(x[0].removesuffix(".tar.gz").rsplit("_", 1)[1])):
            if Path(name).name != name or not name.startswith(f"WenetSpeech4TTS_{subset}_"):
                raise ValueError(f"无效压缩包名称：{name}")
            jobs.append((root / subset / name, md5))
    return jobs


def save_flac(pcm, rate, target, subtype):
    target = target.with_suffix(".flac")
    dtype = "int16" if subtype == "PCM_16" else "int32"
    valid = False
    if target.exists():
        restored, old_rate = sf.read(target, dtype=dtype, always_2d=True)
        valid = old_rate == rate and np.array_equal(restored, pcm)
    if not valid:
        temp = target.with_suffix(".tmp")
        sf.write(temp, pcm, rate, format="FLAC", subtype=subtype)
        restored, old_rate = sf.read(temp, dtype=dtype, always_2d=True)
        if old_rate != rate or not np.array_equal(restored, pcm):
            raise RuntimeError(f"FLAC 无损校验失败：{target}")
        temp.replace(target)
    # 旧任务可能保留同一 ID 的 WAV，校验后的 FLAC 只保留一份。
    target.with_suffix(".wav").unlink(missing_ok=True)
    return target, len(pcm) / rate


def save_audio(raw, target):
    """避开虚拟文件回调的 libffi 冲突；逐条校验 FLAC 还原值。"""
    try:
        with wave.open(io.BytesIO(raw)) as source:
            if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
                raise wave.Error("保留原 WAV")
            rate, channels = source.getframerate(), source.getnchannels()
            pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").reshape(-1, channels)
        return save_flac(pcm, rate, target, "PCM_16")
    except wave.Error:
        # 有些原 WAV 的头不被 wave 接受，用真实临时文件交给 libsndfile。
        temp = target.with_suffix(".source")
        temp.write_bytes(raw)
        info = sf.info(temp)
        if info.subtype in ("PCM_16", "PCM_24"):
            dtype = "int16" if info.subtype == "PCM_16" else "int32"
            pcm, rate = sf.read(temp, dtype=dtype, always_2d=True)
            result = save_flac(pcm, rate, target, info.subtype)
            temp.unlink()
            return result
        # 浮点等不能无损表示为 FLAC 的格式保留原字节。
        temp.replace(target)
        target.with_suffix(".flac").unlink(missing_ok=True)
        return target, info.duration


def verify_part(manifest, folder, stats):
    digest, count = hashlib.sha256(), 0
    with manifest.open("rb") as source:
        for line in source:
            digest.update(line)
            item = json.loads(line)
            audio = Path(item["audio"])
            if audio.parent != folder or audio.is_symlink() or not audio.is_file():
                raise RuntimeError(f"音频缺失或路径越界：{audio}")
            count += 1
    audio_count = sum(1 for p in folder.iterdir() if p.suffix in (".flac", ".wav"))
    text_count = sum(1 for _ in (folder / "txts").glob("*.txt"))
    if (count != stats["accepted"] or audio_count != stats["audio_count"]
            or text_count != stats["text_count"] or digest.hexdigest() != stats["manifest_sha256"]):
        raise RuntimeError(f"分片完整性检查失败：{folder.name}")


def prepare_archive(job):
    archive, expected_md5, audio_root, parts, max_length, val_percent, delete = job
    name = archive.name.removesuffix(".tar.gz")
    manifest, stats_path = parts / f"{name}.jsonl", parts / f"{name}.stats.json"
    folder = audio_root / archive.parent.name / name
    if not folder.resolve().is_relative_to(audio_root.resolve()):
        raise RuntimeError(f"输出目录越界：{folder}")
    tokenizer = PinyinTokenizer()
    settings = {"max_length": max_length, "val_percent": val_percent,
                "tokenizer": tokenizer.fingerprint, "version": 2}
    if stats_path.exists() and manifest.exists():
        stats = json.loads(stats_path.read_text())
        if stats.get("settings") == settings and stats.get("verified"):
            verify_part(manifest, folder, stats)
            if delete and archive.exists():
                if (archive.stat().st_size != stats["source_size"]
                        or archive.stat().st_mtime_ns != stats["source_mtime_ns"]
                        or expected_md5 and stats["source_md5"] != expected_md5):
                    raise RuntimeError(f"原包或校验清单已变更：{archive}")
                archive.unlink()
            return stats
    if not archive.is_file():
        raise FileNotFoundError(f"原包不存在，且没有可复用的已验证清单：{archive}")
    (folder / "txts").mkdir(parents=True, exist_ok=True)
    stats = {"archive": name, "settings": settings, "accepted": 0, "rejected": 0,
             "hours": 0.0, "audio_count": 0, "text_count": 0,
             "source_size": archive.stat().st_size, "source_mtime_ns": archive.stat().st_mtime_ns}
    temporary = manifest.with_suffix(".jsonl.tmp")
    pending = {}
    with archive.open("rb") as raw, temporary.open("w", encoding="utf-8") as output, \
            (parts / f"{name}.rejected.jsonl").open("w", encoding="utf-8") as errors:
        reader = HashReader(raw)
        with gzip.GzipFile(fileobj=reader) as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as source:
                for member in source:
                    if not member.isfile():
                        continue
                    path = Path(member.name)
                    data = source.extractfile(member).read()
                    if path.suffix == ".wav":
                        if shutil.disk_usage(audio_root).free < 30 * 1024**3:
                            raise RuntimeError("可用空间不足 30 GiB，保留原包并停止")
                        target, duration = save_audio(data, folder / path.name)
                        pending[path.stem] = (target, duration)
                        stats["audio_count"] += 1
                    elif path.suffix == ".txt" and ("txts" in path.parts or path.stem in pending):
                        # 包括训练不采用的样本，也保留音频及完整原始标注。
                        (folder / "txts" / path.name).write_bytes(data)
                        stats["text_count"] += 1
                        if path.stem not in pending:
                            raise RuntimeError(f"标注没有对应音频：{path.name}")
                        target, duration = pending.pop(path.stem)
                        try:
                            text = data.decode("utf-8").splitlines()[0].split("\t", 1)[1].strip()
                            phones = tokenizer.encode(text)
                            if duration < 0.1 or len(phones) + math.ceil(duration * 75) + 10 > max_length:
                                raise ValueError("音频过短或文本/音频总长度超限")
                            group = path.stem.split("_S", 1)[0]
                            split = "val" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100 < val_percent else "train"
                            record = {"id": path.stem, "text": text, "audio": str(target),
                                      "duration": duration, "group": group, "split": split,
                                      "subset": archive.parent.name}
                            output.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stats["accepted"] += 1
                            stats["hours"] += duration / 3600
                        except (ValueError, IndexError, UnicodeError) as error:
                            stats["rejected"] += 1
                            errors.write(json.dumps({"id": path.stem, "audio": str(target), "error": str(error)}, ensure_ascii=False) + "\n")
                    else:
                        relative = Path(*path.parts[1:])
                        target = folder / "metadata" / relative
                        if not target.resolve().is_relative_to(folder.resolve()):
                            raise ValueError(f"压缩包内路径越界：{path}")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
            # 读完 gzip 尾部，触发 CRC 校验，同时将整个压缩包纳入 MD5。
            while compressed.read(1024 * 1024):
                pass
        if pending or stats["audio_count"] != stats["text_count"]:
            raise RuntimeError(f"{name} 的音频/标注没有完整配对，保留原包")
        stats["source_md5"] = reader.digest.hexdigest()
        if expected_md5 and stats["source_md5"] != expected_md5:
            raise RuntimeError(f"{name} MD5 校验失败，保留原包")
    stats["manifest_sha256"] = hashlib.sha256(temporary.read_bytes()).hexdigest()
    verify_part(temporary, folder, stats)
    temporary.replace(manifest)
    stats["verified"] = True
    temp_stats = stats_path.with_suffix(".tmp")
    temp_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    temp_stats.replace(stats_path)
    if delete:
        archive.unlink()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--subsets", nargs="+", default=["Premium", "Basic"])
    parser.add_argument("--output", default=str(ROOT / "data/wenet_basic_premium.jsonl"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--val-percent", type=int, default=2)
    parser.add_argument("--delete-archives", action="store_true")
    args = parser.parse_args()
    if not 0 < args.val_percent < 100 or args.workers < 1:
        raise ValueError("val-percent 必须在 1..99，workers 必须大于 0")
    root, output = Path(args.root).expanduser().resolve(), Path(args.output).resolve()
    parts, audio_root = output.parent / "wenet_parts", root / "prepared_flac"
    parts.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(exist_ok=True)
    archives = archive_plan(root, args.subsets)
    jobs = [(p, md5, audio_root, parts, args.max_length, args.val_percent, args.delete_archives) for p, md5 in archives]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for index, future in enumerate(as_completed([pool.submit(prepare_archive, job) for job in jobs]), 1):
            stats = future.result()
            print(f"[{index}/{len(jobs)}] {stats['archive']}: {stats['accepted']} 条，"
                  f"{stats['hours']:.1f} h，过滤 {stats['rejected']} 条，校验通过"
                  + ("，原包已清理" if args.delete_archives else ""), flush=True)
    counts, hours, seen, duplicates = {"train": 0, "val": 0}, {"train": 0.0, "val": 0.0}, set(), 0
    with output.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as target:
        for archive, _ in archives:
            with (parts / f"{archive.name.removesuffix('.tar.gz')}.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    record = json.loads(line)
                    if record["id"] in seen:
                        duplicates += 1
                        continue
                    seen.add(record["id"])
                    record["audio"] = os.path.relpath(record["audio"], output.parent)
                    target.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[record["split"]] += 1
                    hours[record["split"]] += record["duration"] / 3600
    if not all(counts.values()):
        raise RuntimeError("训练集或验证集为空，未发布最终清单")
    output.with_suffix(".jsonl.tmp").replace(output)
    summary = {"counts": counts, "hours": hours, "duplicates": duplicates, "archives": len(archives), "subsets": args.subsets}
    output.with_suffix(".stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
