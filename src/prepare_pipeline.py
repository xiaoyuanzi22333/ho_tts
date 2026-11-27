"""监视逐包解压结果，四卡独立提取，最后发布统一缓存入口。"""
import hashlib
import json
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from types import SimpleNamespace
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from src.cache_features import extract_shard, prepare_sample
from src.codec import AudioCodec, SpeakerEncoder, file_hash, CODEC_CKPT, CODEC_CONFIG, SPEAKER_CKPT
from src.pinyin_vocab import PinyinTokenizer
from concurrent.futures import ThreadPoolExecutor

ROOT = Path('/mnt/nas/servers2/ho/TTS/WenetSpeech4TTS')
OUTPUT = ROOT / 'features_sentence_batch_v1'
DOWNLOAD_LOG = Path('/mnt/data1/ho/.tts_migration/download.log')
_FRONTENDS = None


def extract_archive(marker, gpu):
    global _FRONTENDS
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if _FRONTENDS is None:
        _FRONTENDS = AudioCodec(f'cuda:{gpu}'), SpeakerEncoder(), PinyinTokenizer()
    codec, speaker, tokenizer = _FRONTENDS
    marker = Path(marker)
    name = marker.stem
    output = OUTPUT / name
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'cache.json').exists():
        return name
    samples = []
    for wav in sorted((marker.parent / name / 'wavs').glob('*.wav')):
        group = wav.stem.split('_S', 1)[0]
        split = 'val' if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100 < 2 else 'train'
        samples.append(dict(id=wav.stem, audio=str(wav), group=group, split=split))
    if not samples:
        raise RuntimeError(f'Empty archive: {name}')
    settings = dict(version=1, max_length=2048, tokenizer=tokenizer.state_dict(),
                    source_hash=marker.read_text().strip(), source_count=len(samples), shard_size=2048,
                    split_policy='sentence-only-ref2-target2-total6-v1',
                    preprocessing=dict(version=2, frontend='pypinyin+cn2an-v1', max_length=2048,
                        codec_sha256=file_hash(CODEC_CKPT), codec_config_sha256=file_hash(CODEC_CONFIG),
                        speaker_sha256=file_hash(SPEAKER_CKPT), codec_compute='fp32'))
    previous = output / 'settings.json'
    if previous.exists() and json.loads(previous.read_text()) != settings:
        raise ValueError(f'Cache settings changed: {name}')
    previous.write_text(json.dumps(settings, ensure_ascii=False))
    args = SimpleNamespace(root=str(ROOT), output=str(output), batch_size=16, shard_size=2048, max_length=2048)
    prepare = partial(prepare_sample, root=ROOT, tokenizer=tokenizer, speaker=speaker, max_length=2048)
    shards, accepted, modes = [], 0, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(samples), args.shard_size):
            shard, stats = extract_shard(args, start, samples[start:start + args.shard_size], codec, prepare, pool)
            if stats['accepted']:
                shards.append(shard)
            accepted += stats['accepted']
            for key, value in stats['modes'].items():
                modes[key] = modes.get(key, 0) + value
            print(f'GPU {gpu} {name}: {min(start + 2048, len(samples))}/{len(samples)}, cached={accepted}', flush=True)
    if not accepted:
        raise RuntimeError(f'No accepted samples: {name}')
    temporary = output / 'cache.json.tmp'
    temporary.write_text(json.dumps({**settings, 'shards': shards, 'count': accepted, 'modes': modes}, ensure_ascii=False))
    temporary.replace(output / 'cache.json')
    return name


def publish(expected):
    configs = [(name, json.loads((OUTPUT / name / 'cache.json').read_text())) for name in sorted(expected)]
    result = dict(configs[0][1])
    result.update(shards=[], count=0, source_count=0, modes={})
    digest = hashlib.sha256()
    for name, info in configs:
        if info['tokenizer'] != result['tokenizer'] or info['preprocessing'] != result['preprocessing']:
            raise ValueError('Incompatible archive caches')
        result['shards'].extend(f'{name}/{shard}' for shard in info['shards'])
        result['count'] += info['count']
        result['source_count'] += info['source_count']
        digest.update((name + info['source_hash']).encode())
        for key, value in info['modes'].items():
            result['modes'][key] = result['modes'].get(key, 0) + value
    result['source_hash'] = digest.hexdigest()
    temporary = OUTPUT / 'cache.json.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False))
    temporary.replace(OUTPUT / 'cache.json')
    print(f'ALL CACHE READY: {result["count"]} samples, {len(configs)} archives', flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pools = [ProcessPoolExecutor(1, mp_context=mp.get_context('spawn')) for _ in range(4)]
    running, attempts, complete = {}, {}, set()
    try:
        while True:
            for gpu, (marker, future) in list(running.items()):
                if future.done():
                    del running[gpu]
                    try:
                        complete.add(future.result())
                        print('ARCHIVE CACHE READY', marker.stem, flush=True)
                    except Exception as error:
                        print('TASK FAILED', marker.stem, repr(error), flush=True)
                        if attempts[marker.stem] >= 3:
                            raise
            ready = {p.stem: p for subset in ('Basic', 'Premium') for p in (ROOT / subset).glob('*.ready')}
            busy = {p.stem for p, _ in running.values()}
            for gpu in range(4):
                if gpu in running:
                    continue
                pending = sorted(set(ready) - complete - busy)
                if not pending:
                    break
                name = pending[0]
                attempts[name] = attempts.get(name, 0) + 1
                running[gpu] = ready[name], pools[gpu].submit(extract_archive, str(ready[name]), gpu)
                busy.add(name)
                print('ASSIGNED', name, 'GPU', gpu, flush=True)
            if 'ALL DATA READY' in DOWNLOAD_LOG.read_text(errors='replace') and not running and set(ready) == complete:
                if len(complete) != 40:
                    raise RuntimeError(f'Expected 40 archives, found {len(complete)}')
                publish(complete)
                break
            time.sleep(10)
    finally:
        for pool in pools:
            pool.shutdown(wait=True)


if __name__ == '__main__':
    main()
