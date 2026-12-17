import sys
from pathlib import Path
import torch,torchaudio
from model import AblationModel
r=Path(__file__).resolve().parent
torch.set_num_threads(2)
m=AblationModel(r/'src/agtts_config.yaml','both').eval()
with torch.inference_mode():codes,stop=m.generate([1,2,3],max_tokens=4)
sys.path.insert(0,'/mnt/data1/ho/tts/WavTokenizer')
from decoder.pretrained import WavTokenizer
p=Path('/mnt/data1/ho/tts/ckpt_codec')
c=WavTokenizer.from_pretrained0802(str(p/'wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml'),str(p/'WavTokenizer_small_320_24k_4096.ckpt')).eval()
with torch.inference_mode():
 ids=torch.tensor([codes or [0,1,2,3]])
 w=c.decode(c.codes_to_features(ids),bandwidth_id=torch.tensor([0])).reshape(1,-1).float()
 torchaudio.save(str(r/'decoder_check.wav'),w,24000,encoding='PCM_S',bits_per_sample=16,backend='soundfile')
print('GENERATION_DECODER_CHECK_PASS',len(codes),w.shape,flush=True)
