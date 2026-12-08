"""本地逐包暂存、四卡提取，校验回写 NAS 后释放暂存空间。"""
import os
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import HfApi, hf_hub_download
import src.prepare_pipeline as features

NAS = features.ROOT
STAGE = Path('/mnt/data1/ho/.tts_stage')
TOKEN_FILE = Path('/mnt/data1/ho/.tts_migration/hf_token')
REPO = 'Wenetspeech4TTS/WenetSpeech4TTS'


def rsync(source, target, *options):
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-rt', '--partial', *options, str(source) + '/', str(target) + '/'], check=True)


def process_archive(filename, gpu):
    name = Path(filename).name.removesuffix('.tar.gz')
    subset = filename.split('/')[0]
    work = STAGE / name
    root = work / 'root'
    root.mkdir(parents=True, exist_ok=True)
    token = TOKEN_FILE.read_text().strip()
    catalog = (NAS / subset / f'{subset}_md5check.txt').read_text()
    expected = re.search(r'\b[0-9a-fA-F]{32}\b', next(x for x in catalog.splitlines() if Path(filename).name in x)).group().lower()
    marker = root / subset / (name + '.ready')
    if not marker.exists():
        archive = root / filename
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists() and (NAS / filename).exists():
            print('STAGE existing archive', name, flush=True)
            shutil.copyfile(NAS / filename, archive)
        if not archive.exists():
            print('DOWNLOAD LOCAL', name, 'GPU slot', gpu, flush=True)
            hf_hub_download(REPO, filename, repo_type='dataset', token=token, local_dir=str(root))
        md5 = hashlib.md5()
        with archive.open('rb') as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                md5.update(block)
        if md5.hexdigest() != expected:
            archive.unlink()
            raise ValueError(f'Archive checksum mismatch: {name}')
        print('EXTRACT LOCAL', name, flush=True)
        with tarfile.open(archive, 'r:gz') as tar:
            tar.extractall(archive.parent, filter='data')
        marker.write_text(expected)
        archive.unlink()
    local_cache = root / 'features_sentence_batch_v1' / name
    previous = NAS / 'features_sentence_batch_v1' / name
    if previous.is_dir() and not local_cache.exists():
        rsync(previous, local_cache, '--exclude=*.tmp')
    # 每个独立 GPU 进程复用模型；元数据里的音频路径仍相对于统一数据根目录。
    features.ROOT = root
    features.OUTPUT = root / 'features_sentence_batch_v1'
    features.extract_archive(str(marker), gpu)
    print('LOCAL CACHE READY', name, flush=True)
    return filename


def export_archive(filename):
    name = Path(filename).name.removesuffix('.tar.gz')
    subset = filename.split('/')[0]
    work = STAGE / name
    root = work / 'root'
    source = root / subset / name
    target = NAS / subset / name
    marker = NAS / subset / (name + '.ready')
    if not marker.exists():
        print('EXPORT AUDIO', name, flush=True)
        rsync(source, target)
        # rsync 校验传输内容，再确认所有文件的大小和时间均已同步。
        check = subprocess.check_output(['rsync', '-rtn', '--out-format=%n', str(source) + '/', str(target) + '/'], text=True)
        if check.strip():
            raise RuntimeError(f'Audio transfer incomplete: {name}')
        shutil.copyfile(root / subset / (name + '.ready'), marker)
    source_cache = root / 'features_sentence_batch_v1' / name
    target_cache = NAS / 'features_sentence_batch_v1' / name
    rsync(source_cache, target_cache, '--exclude=cache.json', '--exclude=*.tmp')
    for path in source_cache.rglob('*'):
        if path.is_file() and not any(part.endswith('.tmp') for part in path.relative_to(source_cache).parts):
            if path.name == 'cache.json':
                continue
            if features.file_hash(path) != features.file_hash(target_cache / path.relative_to(source_cache)):
                raise RuntimeError(f'Cache checksum mismatch: {path}')
    temporary = target_cache / 'cache.json.tmp'
    shutil.copyfile(source_cache / 'cache.json', temporary)
    temporary.replace(target_cache / 'cache.json')
    (NAS / filename).unlink(missing_ok=True)
    # 仅清理本任务明确命名的暂存目录，NAS 发布成功后才删除。
    if work.resolve().parent != STAGE.resolve():
        raise ValueError('Invalid staging path')
    shutil.rmtree(work)
    print('NAS VERIFIED; LOCAL REMOVED', name, flush=True)
    return name


def main():
    STAGE.mkdir(parents=True, exist_ok=True)
    token = TOKEN_FILE.read_text().strip()
    files = HfApi(token=token).list_repo_files(REPO, repo_type='dataset')
    archives = sorted(x for x in files if x.split('/')[0] in ('Basic', 'Premium') and x.endswith('.tar.gz'))
    if len(archives) != 40:
        raise RuntimeError(f'Unexpected archive count: {len(archives)}')
    for subset in ('Basic', 'Premium'):
        hf_hub_download(REPO, f'{subset}/{subset}_md5check.txt', repo_type='dataset', token=token, local_dir=str(NAS))
    done = {Path(x).name.removesuffix('.tar.gz') for x in archives
            if (NAS / 'features_sentence_batch_v1' / Path(x).name.removesuffix('.tar.gz') / 'cache.json').exists()}
    print('REUSE NAS CACHES', len(done), flush=True)
    pools = [ProcessPoolExecutor(1, mp_context=mp.get_context('spawn')) for _ in range(4)]
    exports = ThreadPoolExecutor(2)
    running, copying, tries = {}, {}, {}
    try:
        while len(done) < len(archives):
            for gpu, (filename, future) in list(running.items()):
                if future.done():
                    del running[gpu]
                    try:
                        result = future.result()
                        copying[result] = exports.submit(export_archive, result)
                    except Exception as error:
                        print('LOCAL TASK FAILED', filename, repr(error), flush=True)
                        if tries[filename] >= 3:
                            raise
            for filename, future in list(copying.items()):
                if future.done():
                    done.add(future.result())
                    del copying[filename]
                    print(f'PROGRESS {len(done)}/40 NAS packages ready', flush=True)
            busy = {x for x, _ in running.values()} | set(copying)
            for gpu in range(4):
                # 至多 8 包暂存，机械盘保留至少 100 GiB；慢速回写会产生背压。
                if gpu in running or len(running) + len(copying) >= 8:
                    continue
                if shutil.disk_usage(STAGE).free < 100 * 1024**3:
                    continue
                pending = [x for x in archives if Path(x).name.removesuffix('.tar.gz') not in done and x not in busy]
                if not pending:
                    break
                filename = pending[0]
                tries[filename] = tries.get(filename, 0) + 1
                running[gpu] = filename, pools[gpu].submit(process_archive, filename, gpu)
                busy.add(filename)
                print('ASSIGNED LOCAL', filename, 'GPU', gpu, flush=True)
            time.sleep(5)
        features.publish(done)
    finally:
        exports.shutdown(wait=True)
        for pool in pools:
            pool.shutdown(wait=True)


if __name__ == '__main__':
    main()
