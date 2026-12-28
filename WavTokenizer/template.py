from pathlib import Path

from encoder.utils import convert_audio
import torchaudio
import torch
from decoder.pretrained import WavTokenizer


device=torch.device('cpu')
ROOT = Path(__file__).resolve().parents[1]

config_path = str(ROOT / "ckpt_codec/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml")
model_path = str(ROOT / "ckpt_codec/WavTokenizer_small_320_24k_4096.ckpt")
audio_path = str(ROOT / "wav/Donald_Trump.wav")

wavtokenizer = WavTokenizer.from_pretrained0802(config_path, model_path)
wavtokenizer = wavtokenizer.to(device)


wav, sr = torchaudio.load(audio_path)
wav = convert_audio(wav, sr, 24000, 1) 
bandwidth_id = torch.tensor([0])
wav=wav.to(device)
features,discrete_code= wavtokenizer.encode_infer(wav, bandwidth_id=bandwidth_id)
rec_features = wavtokenizer.codes_to_features(discrete_code)
audio_out = wavtokenizer.decode(rec_features, bandwidth_id=bandwidth_id) 


audio_outpath = str(ROOT / "wav/Donald_Trump_codec.wav")
torchaudio.save(audio_outpath, audio_out, sample_rate=24000, encoding='PCM_S', bits_per_sample=16)