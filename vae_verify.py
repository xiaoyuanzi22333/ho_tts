import torch
from indextts.vqvae.xtts_dvae import DiscreteVAE
from omegaconf import OmegaConf
from indextts.BigVGAN.models import BigVGAN as Generator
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


def visualize_mel_spectrograms(original_mel, reconstructed_mel, save_path=None, 
                                sample_rate=24000, hop_length=256, 
                                colormap='magma', figsize=(15, 10)):
    """
    可视化mel频谱图，包括原始、重建和差异对比
    
    Args:
        original_mel: 原始mel频谱图 [B, n_mels, T] 或 [n_mels, T]
        reconstructed_mel: 重建的mel频谱图 [B, n_mels, T] 或 [n_mels, T]
        save_path: 保存路径，如果为None则显示
        sample_rate: 采样率
        hop_length: hop length用于计算时间轴
        colormap: matplotlib colormap名称 ('magma', 'viridis', 'inferno', 'plasma'等)
        figsize: 图像大小
    """
    # 处理batch维度
    if original_mel.dim() == 3:
        original_mel = original_mel[0]  # 取第一个batch
    if reconstructed_mel.dim() == 3:
        reconstructed_mel = reconstructed_mel[0]
    
    # 转换为numpy并detach
    if isinstance(original_mel, torch.Tensor):
        original_mel = original_mel.detach().cpu().numpy()
    if isinstance(reconstructed_mel, torch.Tensor):
        reconstructed_mel = reconstructed_mel.detach().cpu().numpy()
    
    # 检查形状并处理不对齐
    orig_shape = original_mel.shape
    recon_shape = reconstructed_mel.shape
    n_mels_orig, n_frames_orig = orig_shape
    n_mels_recon, n_frames_recon = recon_shape
    
    # 计算各自的时间轴（秒）
    time_axis_orig = np.arange(n_frames_orig) * hop_length / sample_rate
    time_axis_recon = np.arange(n_frames_recon) * hop_length / sample_rate
    
    # 计算差异（截取到最小长度）
    min_frames = min(n_frames_orig, n_frames_recon)
    if n_frames_orig != n_frames_recon:
        print(f"Warning: Time dimension mismatch - Original: {n_frames_orig}, Reconstructed: {n_frames_recon}")
        print(f"Truncating to min length: {min_frames} frames for difference calculation")
        orig_aligned = original_mel[:, :min_frames]
        recon_aligned = reconstructed_mel[:, :min_frames]
        diff = np.abs(orig_aligned - recon_aligned)
        time_axis_diff = np.arange(min_frames) * hop_length / sample_rate
    else:
        diff = np.abs(original_mel - reconstructed_mel)
        time_axis_diff = time_axis_orig
    
    # 创建子图
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # 确定统一的vmin和vmax（使用原始mel的范围）
    vmin = min(original_mel.min(), reconstructed_mel.min())
    vmax = max(original_mel.max(), reconstructed_mel.max())
    
    # 1. 原始mel频谱图
    im1 = axes[0].imshow(original_mel, aspect='auto', origin='lower', 
                         interpolation='nearest', cmap=colormap,
                         vmin=vmin, vmax=vmax,
                         extent=[time_axis_orig[0], time_axis_orig[-1], 0, n_mels_orig])
    axes[0].set_title(f'Original Mel Spectrogram ({n_frames_orig} frames, {time_axis_orig[-1]:.2f}s)\nRange: [{original_mel.min():.2f}, {original_mel.max():.2f}]', 
                      fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Mel Frequency Bin', fontsize=10)
    plt.colorbar(im1, ax=axes[0], label='Log Magnitude')
    
    # 2. 重建mel频谱图
    im2 = axes[1].imshow(reconstructed_mel, aspect='auto', origin='lower',
                         interpolation='nearest', cmap=colormap,
                         vmin=vmin, vmax=vmax,
                         extent=[time_axis_recon[0], time_axis_recon[-1], 0, n_mels_recon])
    axes[1].set_title(f'Reconstructed Mel Spectrogram ({n_frames_recon} frames, {time_axis_recon[-1]:.2f}s)\nRange: [{reconstructed_mel.min():.2f}, {reconstructed_mel.max():.2f}]', 
                      fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Mel Frequency Bin', fontsize=10)
    plt.colorbar(im2, ax=axes[1], label='Log Magnitude')
    
    # 3. 差异图（只显示对齐的部分）
    im3 = axes[2].imshow(diff, aspect='auto', origin='lower',
                         interpolation='nearest', cmap='hot',
                         extent=[time_axis_diff[0], time_axis_diff[-1], 0, n_mels_orig])
    axes[2].set_title(f'Absolute Difference (aligned to {min_frames} frames)\nMax: {diff.max():.4f}, Mean: {diff.mean():.4f}', 
                      fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Time (seconds)', fontsize=10)
    axes[2].set_ylabel('Mel Frequency Bin', fontsize=10)
    plt.colorbar(im3, ax=axes[2], label='Absolute Difference')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    return fig


def visualize_mel_comparison_simple(original_mel, reconstructed_mel, additional_mel=None, save_path=None):
    """
    简单的并排对比可视化
    """
    # 处理batch维度
    if original_mel.dim() == 3:
        original_mel = original_mel[0]
    if reconstructed_mel.dim() == 3:
        reconstructed_mel = reconstructed_mel[0]
    if additional_mel is not None:
        if additional_mel.dim() == 3:
            additional_mel = additional_mel[0]
    
    # 转换为numpy
    if isinstance(original_mel, torch.Tensor):
        original_mel = original_mel.detach().cpu().numpy()
    if isinstance(reconstructed_mel, torch.Tensor):
        reconstructed_mel = reconstructed_mel.detach().cpu().numpy()
    if additional_mel is not None:
        if isinstance(additional_mel, torch.Tensor):
            additional_mel = additional_mel.detach().cpu().numpy()
    
    # 检查形状
    orig_shape = original_mel.shape
    recon_shape = reconstructed_mel.shape
    n_frames_orig = orig_shape[-1]
    n_frames_recon = recon_shape[-1]
    if additional_mel is not None:
        additional_shape = additional_mel.shape
        n_frames_additional = additional_shape[-1]
    
    fig, axes = plt.subplots(1, 3, figsize=(24, 4))
    
    vmin = min(original_mel.min(), reconstructed_mel.min())
    vmax = max(original_mel.max(), reconstructed_mel.max())
    
    im1 = axes[0].imshow(original_mel, aspect='auto', origin='lower', 
                         cmap='magma', vmin=vmin, vmax=vmax)
    axes[0].set_title(f'Original Mel ({n_frames_orig} frames)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Mel Bin')
    plt.colorbar(im1, ax=axes[0])
    
    im2 = axes[1].imshow(reconstructed_mel, aspect='auto', origin='lower',
                         cmap='magma', vmin=vmin, vmax=vmax)
    axes[1].set_title(f'Reconstructed Mel ({n_frames_recon} frames)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Mel Bin')
    plt.colorbar(im2, ax=axes[1])
    
    if additional_mel is not None:
        im3 = axes[2].imshow(additional_mel, aspect='auto', origin='lower',
                             cmap='magma', vmin=vmin, vmax=vmax)
        axes[2].set_title(f'Additional Mel ({n_frames_additional} frames)', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('Mel Bin')
        plt.colorbar(im3, ax=axes[2])
    
    if n_frames_orig != n_frames_recon:
        fig.suptitle(f'⚠️ Time dimension mismatch: {n_frames_orig} vs {n_frames_recon} frames', 
                     fontsize=10, color='orange', y=0.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    return fig



def main():
    device = torch.device("cuda")
    vae = load_vae("checkpoints/dvae.pth").to(device)
    # gan = load_gan("checkpoints/bigvgan_generator.pth").to(device)
    
    # wav_path = "/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_audio_segmented/0099_1.wav"
    # wav_path = "/home/jovyan/work/huangbaixiang/xvideo/XVideos_国产_1000_audio_segmented/0015_0.wav"
    # wav_path = "/home/jovyan/work/huangbaixiang/Japanese_dataset/ASMR-Archive-Processed/2022-08/asmr-000000/e25dc86f02c353623a10.flac"
    wav_path = "0099_2_verbal.wav"
    
    audio_data, audio_sr = torchaudio.load(wav_path)
    if audio_sr != 24000:
            audio_data = torchaudio.transforms.Resample(audio_sr, 24000)(audio_data)
    wav = audio_data.mean(dim=0, keepdim=True)
    mel = MelSpectrogramFeatures()(wav)
    mel = mel.to(device)
    
    output = vae.infer(mel)
    output = output[0]
    
    # additional_codes = torch.tensor([[4136, 6287, 6205, 7178, 5579, 3361, 3698, 5565, 5489, 6257, 1824, 6839,
    #      7571, 5326, 6919, 6486, 2732, 7992, 2197, 7532, 5472, 7790, 5653, 5776,
    #      7213, 3931, 5082, 7454, 5646, 4862, 5528, 7253, 7318, 7910, 6218, 7776,
    #      6176, 7355,  119, 7543,  802, 7591, 5097, 5234, 7815, 7651, 3606, 5154,
    #       546, 5641, 3248, 7536, 7438, 7736, 4431, 7860, 6040, 8081, 7246, 7220,
    #      4559, 5404, 8007, 7275, 6734, 2310, 7953, 3600, 4585, 7250, 6327, 7548,
    #      5445, 5951, 6125, 5654, 6535, 6713, 7415, 8087, 7047, 6214, 3203, 7471,
    #      7839, 7891, 7632, 7098, 7747, 5923, 6960, 6201, 3526, 7598, 3588, 6794]],
    #    device='cuda:0')
    
    # additional_codes = torch.tensor([[4136, 5579, 1824, 7047, 2732, 5776, 5565, 7532, 2197, 7178, 7598, 2310,
    #       725, 7507, 5326, 3931, 6486, 7992, 7415, 3698, 7318, 7454, 6726, 6946,
    #      6990, 7776, 6520, 1688, 6648, 6176, 7355, 2507, 7910, 7591,  802, 5097,
    #      6382, 6012, 7454, 3606, 7290, 5641, 2532, 5303, 7536, 4133, 7250, 7872,
    #      3254, 6040, 8081, 7246, 7953, 7275,  866, 7885, 4585, 6734, 7548, 5726,
    #      6713, 6214, 6850, 4555, 4192, 7830, 6711, 7909, 7471, 8135, 7839, 7174,
    #      5321, 5421, 6535, 4731, 5404, 3351, 6370, 8007]], device='cuda:0')
    
    # additional_codes = torch.tensor([[5326, 7178, 7532, 3361, 5565, 5489, 5579, 6205, 6839, 7775, 2310,  725,
    #      7507, 6257, 2197, 6919, 6960, 2732, 3698, 7598, 7454, 6287, 7736, 7415,
    #      6486, 7992, 4400, 3931, 5472, 6214, 7318, 7776, 7205, 3554, 6946, 7454,
    #      7571, 4247, 8115, 7953, 7355, 4862, 5876, 7910,  802, 5097, 6382, 6990,
    #      7454, 3606, 6291, 4424, 5008, 7275, 7250, 6713, 7548, 6850, 3422, 6040,
    #      7246, 5940, 3351, 4559,  866, 8007, 7401, 6254, 7651, 7560, 5404, 6734,
    #      7174, 6327, 7536, 8135,  412, 5303, 7885, 4585, 6648, 7692, 6753, 7979,
    #      8052, 7632, 7181, 6201, 4011, 3203, 7471, 6176, 7891, 5462, 6344, 5923,
    #      6049, 1824, 6818, 4133, 7220, 7263, 8093, 3573, 4711, 2085, 6856, 3526,
    #      5653, 6122]], device='cuda:0')
    
    additional_codes = torch.tensor([[6214, 7355, 7632, 6327, 7246, 7047, 5579, 4011, 3931, 7318, 5983, 5326,
         7178, 7598, 2310,  725, 7507, 6257, 2197, 6839, 6960, 2732, 6287, 5565,
         5489, 3698, 7220, 3361, 5525, 7532, 5776, 6205, 6567, 6919, 7736, 5923,
         6486, 4136, 7213, 7415, 7108, 7454, 7714, 5528, 6344, 7776, 6520, 4079,
         6648, 6176, 7953, 2507, 7910, 6473,  802, 5873, 6382, 6990, 7454, 3606,
         7290, 5641, 3173, 2218, 7536, 6237, 6734, 4431, 7860, 6040, 8081, 7246,
         5940, 7885, 4559,  866, 8007, 7706, 7250, 6532, 6368, 7651, 8135,  412,
         5303, 5404, 7949, 8122, 6254, 6208, 7692, 8186, 1289, 3705, 4560, 4731,
         8140, 7564, 7136, 8052, 6024, 7094, 3528, 6796, 2055, 1712]],
       device='cuda:0')
    
    additional_mel = vae.decode(additional_codes)[0]
    
    print(vae.get_codebook_indices(mel))
    print(vae.get_codebook_indices(output))
    
    
    
    # 可视化对比
    print("Visualizing mel spectrograms...")
    visualize_mel_spectrograms(
        mel, 
        output, 
        save_path="mel_comparison.png",
        sample_rate=24000,
        hop_length=256
    )
    
    # 简单对比
    visualize_mel_comparison_simple(
        mel,
        output,
        additional_mel if additional_mel is not None else None,
        save_path="mel_comparison_simple.png"
    )
    
    print(f"Original mel stats: min={mel.min():.4f}, max={mel.max():.4f}, mean={mel.mean():.4f}, shape={mel.shape}")
    print(f"Reconstructed mel stats: min={output.min():.4f}, max={output.max():.4f}, mean={output.mean():.4f}, shape={output.shape}")
    
    # 计算差异（处理不对齐）
    if mel.shape != output.shape:
        min_frames = min(mel.shape[-1], output.shape[-1])
        mel_aligned = mel[..., :min_frames]
        output_aligned = output[..., :min_frames]
        diff = torch.abs(mel_aligned - output_aligned)
        print(f"⚠️ Shape mismatch detected! Computing difference on aligned frames ({min_frames})")
    else:
        diff = torch.abs(mel - output)
    print(f"Difference (aligned): max={diff.max():.4f}, mean={diff.mean():.4f}")


if __name__ == "__main__":
    main()
