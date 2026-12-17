import csv
import datetime
import fcntl
from pathlib import Path
import subprocess
import time

ROOT = Path('/mnt/data1/ho/tts')
LOCK = (ROOT / 'logs/gpu_watch.lock').open('w')
fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)

def log(message):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'), message, flush=True)

def free_gpus():
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=20)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True, timeout=20)
    occupied = set(apps.splitlines())
    free = []
    for row in csv.reader(info.splitlines()):
        index, uuid, memory, usage = [x.strip() for x in row]
        if uuid not in occupied and int(memory) < 512 and int(usage) < 5:
            free.append(int(index))
    return free

while True:
    if subprocess.run(['tmux', 'has-session', '-t', '=ho'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        log('ho already exists; monitor exiting to prevent duplicate training')
        break
    try:
        free = free_gpus()
        log(f'Free GPUs: {free}; require >=3 free GPUs and CUDA 2,3 both free')
        if len(free) >= 3 and {2, 3}.issubset(free):
            time.sleep(5)
            free = free_gpus()
            if len(free) >= 3 and {2, 3}.issubset(free):
                subprocess.run(['tmux', 'new-session', '-d', '-s', 'ho', '-n', 'train', 'bash /mnt/data1/ho/tts/run_two_gpu.sh'], check=True)
                time.sleep(5)
                if subprocess.run(['tmux', 'has-session', '-t', '=ho'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                    raise RuntimeError('Training exited immediately; inspect logs/tts_cached_2gpu/terminal.log')
                log('Started training in tmux ho on physical CUDA 2,3; monitor complete')
                break
    except Exception as error:
        log(f'Check/start error: {error}')
    log('Next check in 3600 seconds')
    time.sleep(3600)
