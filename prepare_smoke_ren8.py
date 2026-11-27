from pathlib import Path
import json
from omegaconf import OmegaConf
ROOT=Path('/mnt/data1/ho/tts')
source=Path('/mnt/nas/servers2/ho/TTS/WenetSpeech4TTS/features_sentence_batch_v1')
info=json.loads((source/'cache.json').read_text())
output=ROOT.parent/'.migration/smoke_cache';output.mkdir(parents=True,exist_ok=True)
shard=info['shards'][0];folder=output/'sample';folder.mkdir(exist_ok=True)
selected=[];counts={'train':0,'val':0}
for line in (source/shard/'index.jsonl').open():
 item=json.loads(line)
 if counts[item['split']]<2:selected.append(line);counts[item['split']]+=1
 if min(counts.values())==2:break
assert min(counts.values())==2
(folder/'index.jsonl').write_text(''.join(selected))
for name in ('audio.bin','text.bin','speaker.bin'):
 p=folder/name
 if not p.exists():p.symlink_to(source/shard/name)
info.update(shards=['sample'],count=4,source_count=4)
(output/'cache.json').write_text(json.dumps(info))
cfg=OmegaConf.load(ROOT/'config/train_cached_2gpu.yaml')
cfg.update(data_manifest=str(output),log_dir=str(ROOT.parent/'.migration/smoke_train'),batch_size=1,accum_steps=1,num_workers=0,max_steps=2,max_epochs=3,warmup_steps=0,eval_steps=2,save_steps=2,val_batches=1,eval_max_tokens=32)
OmegaConf.save(cfg,ROOT.parent/'.migration/smoke.yaml')
from src.cached_dataset import CachedTTSDataset
train=CachedTTSDataset(output)
x=train[0]
assert x['speaker_embedding'].shape==(192,)
assert 0<=x['audio_token'].min() and x['audio_token'].max()<4096
print('NAS cached reader validated; small DDP cache prepared')
