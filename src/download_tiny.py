"""流式取 WenetSpeech4TTS 中少量 wav/txt 配对，不下载完整 tar.gz。"""
import argparse
import json
import tarfile
from pathlib import Path, PurePosixPath

import requests
from huggingface_hub import get_token, hf_hub_url


class LimitedReader:
    def __init__(self, raw, limit):
        self.raw, self.limit, self.count = raw, limit, 0

    def read(self, size=-1):
        if self.count >= self.limit:
            raise RuntimeError("达到下载字节上限，已停止，未下载整个压缩包")
        data = self.raw.read(min(size if size >= 0 else 65536, self.limit - self.count))
        self.count += len(data)
        return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/wenet_tiny")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--max-mb", type=int, default=128)
    parser.add_argument("--archive", default="Premium/WenetSpeech4TTS_Premium_0.tar.gz")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.jsonl").exists():
        raise FileExistsError("已有 manifest，请使用新的 output")
    headers = {"Authorization": "Bearer " + get_token()} if get_token() else {}
    url = hf_hub_url("Wenetspeech4TTS/WenetSpeech4TTS", args.archive, repo_type="dataset")
    pending, records = {}, []
    with requests.get(url, headers=headers, stream=True, timeout=60) as response:
        if response.status_code in (401, 403):
            raise RuntimeError("无数据集权限：请先用当前 HF 账号申请 WenetSpeech4TTS 访问权限")
        response.raise_for_status()
        reader = LimitedReader(response.raw, args.max_mb * 1024**2)
        try:
            with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                for member in archive:
                    name = PurePosixPath(member.name)
                    if not member.isfile() or name.suffix not in (".wav", ".txt"):
                        continue
                    if member.size > 10 * 1024**2:
                        continue
                    parts = pending.setdefault(name.stem, {})
                    parts[name.suffix] = archive.extractfile(member).read()
                    if ".wav" not in parts or ".txt" not in parts:
                        continue
                    text = parts[".txt"].decode("utf-8").splitlines()[0].split("\t", 1)[1]
                    filename = f"sample_{len(records):04d}.wav"
                    (output / filename).write_bytes(parts[".wav"])
                    records.append({"id": name.stem, "text": text, "audio": filename})
                    del pending[name.stem]
                    print(f"{len(records)}/{args.count}: {text}", flush=True)
                    if len(records) >= args.count:
                        break
        except RuntimeError as error:
            print(error)
    if not records:
        raise RuntimeError("字节上限内未遇到完整 wav/txt 配对；可提高 max-mb，或提供现成 manifest")
    with open(output / "manifest.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"saved={len(records)}, downloaded={reader.count / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
