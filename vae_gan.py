import torch
from indextts.vqvae.xtts_dvae import DiscreteVAE
from omegaconf import OmegaConf
from indextts.BigVGAN.models import BigVGAN
from torch import nn
import torchaudio
from torchaudio.prototype.pipelines import HIFIGAN_VOCODER_V3_LJSPEECH as bundle
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def safe_log(x: torch.Tensor, clip_val: float = 1e-7) -> torch.Tensor:
    """
    Computes the element-wise logarithm of the input tensor with clipping to avoid near-zero values.

    Args:
        x (Tensor): Input tensor.
        clip_val (float, optional): Minimum value to clip the input tensor. Defaults to 1e-7.

    Returns:
        Tensor: Element-wise logarithm of the input tensor with clipping applied.
    """
    return torch.log(torch.clip(x, min=clip_val))


class MelSpectrogramFeatures(nn.Module):
    def __init__(self, sample_rate=24000, n_fft=1024, hop_length=256, win_length=None,
                 n_mels=100, mel_fmin=0, mel_fmax=None, normalize=False, padding="center"):
        super().__init__()
        if padding not in ["center", "same"]:
            raise ValueError("Padding must be 'center' or 'same'.")
        self.padding = padding
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            power=1,
            normalized=normalize,
            f_min=mel_fmin,
            f_max=mel_fmax,
            n_mels=n_mels,
            center=padding == "center",
        )

    def forward(self, audio, **kwargs):
        if self.padding == "same":
            pad = self.mel_spec.win_length - self.mel_spec.hop_length
            audio = torch.nn.functional.pad(audio, (pad // 2, pad // 2), mode="reflect")
        mel = self.mel_spec(audio)
        mel = safe_log(mel)
        return mel

def load_vae(vae_path):
    cfg = OmegaConf.load("checkpoints/config.yaml")
    vae = DiscreteVAE(**cfg.vqvae)
    vae.load_state_dict(torch.load(vae_path)['model'])
    return vae


def load_gan(gan_path):
    cfg = OmegaConf.load("checkpoints/config.yaml")
    gan = BigVGAN(cfg.bigvgan)
    gan.load_state_dict(torch.load(gan_path)['generator'])
    gan.remove_weight_norm()
    gan.eval()
    return gan

def main():
    device = torch.device("cuda")
    vae = load_vae("checkpoints/dvae.pth").to(device)
    gan = load_gan("checkpoints/bigvgan_generator.pth").to(device)

    wav_path = "0099_2_verbal.wav"
    audio_data, audio_sr = torchaudio.load(wav_path)
    if audio_sr != 24000:
        audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
    wav = audio_data.mean(dim=0, keepdim=True)
    mel = MelSpectrogramFeatures()(wav)
    mel = mel.to(device)
    
    output, logits = vae.infer(mel)
    output = output[0]
    target_len = 1280
    # `DiscreteVAE.infer` returns logits shaped like [B, T, D] for 1D inputs.
    logits = F.interpolate(logits, size=target_len, mode="linear", align_corners=False)
    output = gan.forward(logits, mel.transpose(1, 2))
    
    torchaudio.save("output.wav", output[0].squeeze(0).cpu(), 24000)
    import ipdb; ipdb.set_trace()


if __name__ == "__main__":
    main()