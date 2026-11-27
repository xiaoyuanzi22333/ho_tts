import torch
from pathlib import Path
from model import AblationModel
r=Path(__file__).resolve().parent
torch.set_num_threads(2)
s=torch.load(r/'data/samples.pt',weights_only=True)
s.sort(key=lambda x:len(x['phone'])+len(x['audio']),reverse=True)
m=AblationModel(r/'src/agtts_config.yaml','both').cuda().train()
with torch.autocast('cuda',dtype=torch.bfloat16):
 d=m.losses(s[:32]);loss=d['audio_sum']/d['audio_count']+.01*d['text_sum']/d['text_count']
loss.backward()
print('WORST_BATCH_PASS', 'max_length',len(s[0]['phone'])+len(s[0]['audio'])+4,'peak_GB',torch.cuda.max_memory_allocated()/1e9,flush=True)
