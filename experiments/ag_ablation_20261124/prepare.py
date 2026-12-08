"""Reuse identical codec targets; restore the old manual pinyin frontend."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import torch
from src.pinyin_vocab import PHONEME2ID

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data"
SOURCE = Path('/mnt/nas/servers2/ho/TTS/BZNSYP/features')


def prepare():
    DEST.mkdir(exist_ok=True)
    for name in ("cache.json", "index.jsonl", "features.npz"):
        target = DEST / name
        if not target.exists():
            tmp = target.with_suffix(target.suffix + '.tmp')
            shutil.copyfile(SOURCE / name, tmp)
            tmp.replace(target)
        print('STAGED', name, target.stat().st_size, flush=True)
    info = json.loads((DEST / 'cache.json').read_text())
    checksum = hashlib.sha256((DEST / 'features.npz').read_bytes()).hexdigest()
    assert checksum == info['features_sha256']
    lines = [x.strip() for x in (ROOT / 'labels.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    labels = {}
    for i, line in enumerate(lines):
        match = re.match(r'^(\d{6})\s+(.+)', line)
        if match:
            labels[match[1]] = (re.sub(r'#[1-4]', '', match[2]), [PHONEME2ID[x] for x in lines[i + 1].split()])
    records = sorted([json.loads(x) for x in (DEST / 'index.jsonl').read_text().splitlines()], key=lambda x:x['id'])
    samples = []
    with np.load(DEST / 'features.npz', allow_pickle=False) as data:
        for row, item in enumerate([json.loads(x) for x in (DEST / 'index.jsonl').read_text().splitlines()]):
            start, end = data['audio_offsets'][row:row+2]
            x = data['audio'][int(start):int(end)].reshape(-1, 3).astype(np.uint16)
            codes = np.stack([x[:, 0] | ((x[:, 1] & 15) << 8), (x[:, 1] >> 4) | (x[:, 2] << 4)], 1).ravel()[:int(data['audio_lengths'][row])]
            text, phones = labels[item['id']]
            assert text == item['text'], (item['id'], text, item['text'])
            assert len(phones) + len(codes) + 4 <= 2048
            samples.append(dict(id=item['id'], text=text, split=item['split'],
                                phone=torch.tensor(phones), audio=torch.tensor(codes.astype(np.int64))))
    samples.sort(key=lambda x:x['id'])
    torch.save(samples, DEST / 'samples.pt')
    manifest = dict(count=len(samples), train=sum(x['split']=='train' for x in samples),
                    val=sum(x['split']=='val' for x in samples), codec_cache_sha256=checksum,
                    manual_labels_sha256=hashlib.sha256((ROOT/'labels.txt').read_bytes()).hexdigest(),
                    frontend='original manual PHONEMES; no speaker condition',
                    note='Shared current FP32 cached codec targets, not a historical online/TF32 reproduction.')
    (DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('DATA_READY', manifest, flush=True)


if __name__ == '__main__':
    prepare()
