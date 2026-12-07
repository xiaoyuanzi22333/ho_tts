"""冻结的两个音频前端：WavTokenizer 24kHz，CAMPPlus 16kHz。"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import onnxruntime as ort
import torch
import torchaudio
from torchaudio.compliance.kaldi import fbank

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "WavTokenizer"))
try:
    from decoder.pretrained import WavTokenizer
except ImportError:
    from WavTokenizer.decoder.pretrained import WavTokenizer

CODEC_CONFIG = ROOT / "ckpt_codec/wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml"
CODEC_CKPT = ROOT / "ckpt_codec/WavTokenizer_small_320_24k_4096.ckpt"
SPEAKER_CKPT = ROOT / "ckpt_speaker/campplus.onnx"

def file_hash(path):
    value = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()

def load_audio(path, sample_rate):
    # SoundFile 不依赖 TorchCodec/CUDA 动态库，输出仍为 [channels, samples]。
    samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(samples.T.copy())
    wav = wav.mean(0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    if not torch.isfinite(wav).all() or wav.size(-1) == 0:
        raise ValueError(f"音频为空或包含 NaN/Inf：{path}")
    return wav

class SpeakerEncoder:
    def __init__(self, path=SPEAKER_CKPT):
        if not Path(path).is_file():
            raise FileNotFoundError(f"缺少 CAMPPlus 权重：{path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def encode(self, audio_path):
        return self.encode_waveform(load_audio(audio_path, 16000))

    def encode_waveform(self, wav):
        if wav.size(-1) < 1600:
            raise ValueError("参考音频过短，至少需要 0.1 秒；克隆建议使用数秒清晰录音")
        feat = fbank(wav, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(0, keepdim=True)
        name = self.session.get_inputs()[0].name
        emb = self.session.run(None, {name: feat[None].numpy()})[0].reshape(-1)
        if emb.shape != (192,) or not np.isfinite(emb).all() or np.linalg.norm(emb) == 0:
            raise ValueError("CAMPPlus 输出不合法，预期 192 维非零向量")
        return torch.from_numpy(emb.copy()).float()

class AudioCodec:
    def __init__(self, device="cpu", config=CODEC_CONFIG, checkpoint=CODEC_CKPT):
        self.device = torch.device(device)
        self.model = WavTokenizer.from_pretrained0802(str(config), str(checkpoint)).to(self.device).eval()
        self.model.requires_grad_(False)
        self.bandwidth_id = torch.tensor([0], device=self.device)

    @torch.inference_mode()
    def encode(self, audio_path):
        return self.encode_waveform(load_audio(audio_path, 24000))

    @torch.inference_mode()
    def encode_waveform(self, wav):
        wav = wav.to(self.device)
        _, codes = self.model.encode_infer(wav, bandwidth_id=self.bandwidth_id)
        if codes.size(0) != 1:
            raise ValueError("当前模型只支持单码本 WavTokenizer")
        return codes.flatten().long().cpu()

    @torch.inference_mode()
    def encode_batch(self, waveforms):
        # 每层按真实长度反射 padding，避免补零污染短音频的尾部 tokens。
        lengths = torch.tensor([x.numel() for x in waveforms], device=self.device)
        wav = torch.nn.utils.rnn.pad_sequence([x.flatten() for x in waveforms], batch_first=True).to(self.device)
        encoder = self.model.feature_extractor.encodec.encoder
        features, lengths = self._encode_layers(encoder.model, wav[:, None], lengths)
        frontend = self.model.feature_extractor
        result = frontend.encodec.quantizer.infer(features, frontend.frame_rate, bandwidth=frontend.bandwidths[0])
        codes = result.codes[0].long().cpu()
        return [row[:n].clone() for row, n in zip(codes, lengths.tolist())]

    def _encode_layers(self, layer, x, lengths):
        name = type(layer).__name__
        if isinstance(layer, torch.nn.Sequential):
            for child in layer:
                x, lengths = self._encode_layers(child, x, lengths)
            return x, lengths
        if name == "SEANetResnetBlock":
            shortcut, _ = self._encode_layers(layer.shortcut, x, lengths)
            hidden, lengths = self._encode_layers(layer.block, x, lengths)
            return shortcut + hidden, lengths
        if name == "SConv1d":
            conv = layer.conv.conv
            stride = conv.stride[0]
            padding = (conv.kernel_size[0] - 1) * conv.dilation[0] + 1 - stride
            out_lengths = (lengths + stride - 1) // stride
            left = padding if layer.causal else padding - padding // 2
            size = x.shape[-1] + (-x.shape[-1]) % stride + padding
            positions = torch.arange(size, device=x.device)[None] - left
            # reflect padding 的索引依赖各自的长度，卷积本身仍是一次 batch 调用。
            period = 2 * (lengths[:, None] - 1)
            indices = positions.remainder(period)
            indices = torch.minimum(indices, period - indices)
            padded = x.gather(2, indices[:, None].expand(-1, x.shape[1], -1))
            return layer.conv(padded), out_lengths
        return layer(x), lengths

    @torch.inference_mode()
    def decode(self, codes):
        codes = torch.as_tensor(codes, device=self.device, dtype=torch.long).reshape(1, -1)
        if codes.numel() == 0 or codes.min() < 0 or codes.max() >= 4096:
            raise ValueError("解码只接受非空的 0..4095 codec tokens")
        features = self.model.codes_to_features(codes)
        wav = self.model.decode(features, bandwidth_id=self.bandwidth_id)
        return wav.reshape(1, -1).float().cpu()

if __name__ == "__main__":
    codec = AudioCodec()
    wav = codec.decode(torch.randint(0, 4096, (1, 100)))
    print(wav.shape)
