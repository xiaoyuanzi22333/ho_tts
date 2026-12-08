"""Check token/label alignment and match the unchanged baseline to the legacy forward."""
import hashlib
from pathlib import Path
import torch
from model import AblationModel

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
samples=torch.load(ROOT/'data/samples.pt', weights_only=True)
samples=[next(x for x in samples if x['id']==name) for name in ['000001','000048']]
hashes=[]
for variant in ['baseline','text','tokens','both']:
    torch.manual_seed(42)
    m=AblationModel(ROOT/'src/agtts_config.yaml',variant).cuda().eval()
    h=hashlib.sha256()
    for key,value in sorted(m.state_dict().items()):
        h.update(key.encode());h.update(value.cpu().numpy().tobytes())
    hashes.append(h.hexdigest())
    ids,tt,at,start=m.pack(samples)
    for i,x in enumerate(samples):
        assert at[i,start[i]]==x['audio'][0]
        assert at[i,start[i]+len(x['audio'])]==4097
        assert int((at[i]!=-100).sum())==len(x['audio'])+1
        assert ids[i,start[i]+1]==x['audio'][0]+1607
        if m.boundaries:
            assert ids[i,0]==m.text_bos and ids[i,start[i]]==m.audio_bos
            assert tt[i,len(x['phone'])]==1608
        else:
            assert ids[i,start[i]]==5704
    with torch.no_grad():
        z=m.wav_head(m.hidden(ids)).float()
        if variant=='baseline':
            reference=m.model_forward(ids,torch.ones(ids.shape[1],ids.shape[1],device='cuda').tril()).float()
            assert torch.equal(z,reference), (z-reference).abs().max()
        prefix=ids[:1,:int(start[0])+1]
        q=m.wav_head(m.hidden(prefix))[0,-1].float()
        assert torch.allclose(q,z[0,start[0]],atol=1e-4,rtol=1e-4)
        changed=ids.clone(); changed[0,start[0]+1:]=1607
        q2=m.wav_head(m.hidden(changed))[0,start[0]].float()
        assert torch.equal(q2,z[0,start[0]]), 'Future token leakage'
    m.train()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        r=m.losses(samples)
        loss=r['audio_sum']/r['audio_count']
        if m.text_loss_enabled:loss=loss+.01*r['text_sum']/r['text_count']
    loss.backward()
    assert (m.text_head.weight.grad is not None)==m.text_loss_enabled
    assert torch.isfinite(m.embedding.weight.grad).all()
    print('CHECK_PASS',variant,'initial_sha256',hashes[-1],flush=True)
    del m
assert len(set(hashes))==1, 'Arms have different initial weights'
print('ALL_CHECKS_PASS',flush=True)
