from math import e
import torch
import shutil
from indextts.utils.checkpoint import load_checkpoint
torch.multiprocessing.set_start_method('spawn', force=True)
import sys
import os
import ipdb
import argparse
from torch.utils.tensorboard import SummaryWriter
import logging
logging.basicConfig(level=logging.WARNING)
from indextts.gpt.model import UnifiedVoice

# DDP相关导入
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from omegaconf import OmegaConf
import time

import torchaudio
from indextts.infer import IndexTTS
from indextts.utils.front import TextNormalizer, TextTokenizer
from indextts.vqvae.xtts_dvae import DiscreteVAE, dvae_wav_to_mel
from indextts.utils.feature_extractors import MelSpectrogramFeatures
import ToJyutping
import re
# from cantonese import g2p, text_normalize
from tqdm import tqdm

from dataset import Emilia_indextts_dataset, UNAL_yue_dataset, zoeng_indextts_dataset, collate_fn



punctuation = ["!", "?", "…", ",", ".", ","]  # @是SP停顿
punctuation.append("-")



def cleanup_ddp():
    """清理DDP环境"""
    dist.destroy_process_group()


def is_main_process():
    """检查是否为主进程"""
    return not dist.is_initialized() or dist.get_rank() == 0


punctuation = ["!", "?", "…", ",", ".", ","]  # @是SP停顿
punctuation.append("-")


class AudioFeatureExtractor:
    """Class to handle audio feature extraction."""

    def __init__(self, cfg_path, dvae_path, sample_rate=24000, device=torch.device("cuda")):
        self.cfg = OmegaConf.load(cfg_path)
        self.dvae = DiscreteVAE(**self.cfg.vqvae).to(device)
        self.device = device
        self.dvae_param = torch.load(dvae_path)
        self.dvae.load_state_dict(self.dvae_param['model'])
        self.mel_extractor = MelSpectrogramFeatures(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            n_mels=100,
            mel_fmin=0,
            mel_fmax=None,
            normalize=False,
        ).to(device)
        

    def audio_to_codes(self, audio_path):
        audio, sr = torchaudio.load(audio_path)
        audio = torchaudio.transforms.Resample(sr, 24000)(audio)
        audio = audio.to(self.device)
        mel = self.mel_extractor(audio)
        codes = self.dvae.get_codebook_indices(mel)
        return codes

    
    def mel_to_codes(self, mel):
        """Convert mel spectrogram to discrete codes."""
        mel = mel.to(self.device)
        codes = self.dvae.get_codebook_indices(mel)
        return codes



def main(args):
    epochs = args.epochs
    batch_size = args.batch_size
    grad_accumulation_steps = args.grad_accumulation_steps
    save_checkpoint = args.save_checkpoint
    save_epochs = args.save_epochs
    enable_logging = args.enable_logging
    cfg_path = args.cfg_path
    dvae_path = args.dvae_path
    
    if args.enable_ddp:
        torch.distributed.init_process_group(backend="nccl")
        rank = torch.distributed.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = torch.distributed.get_world_size()
        print("=" * 30)
        print("DDP initialized")
        print(f"Global rank {rank}, Local rank {local_rank} of {world_size} devices")
        print("=" * 30)
        
        if is_main_process():
            if not os.path.exists(save_checkpoint):
                os.makedirs(save_checkpoint, exist_ok=True)
            if not os.path.exists(args.log_dir):
                os.makedirs(args.log_dir, exist_ok=True)

        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    else:
        if not os.path.exists(save_checkpoint):
            os.makedirs(save_checkpoint, exist_ok=True)
        if not os.path.exists(args.log_dir):
            os.makedirs(args.log_dir, exist_ok=True)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        
    extractor = AudioFeatureExtractor(cfg_path, dvae_path, sample_rate=24000, device=device)
    gpt = UnifiedVoice(**OmegaConf.load(cfg_path).gpt).to(device)
    
    for params in gpt.perceiver_encoder.parameters():
        params.requires_grad = False
    for params in gpt.conditioning_encoder.parameters():
        params.requires_grad = False
    

    mel_embedding_params = set(id(p) for p in gpt.mel_embedding.parameters())
    text_embedding_params = set(id(p) for p in gpt.text_embedding.parameters())
    gpt_params = set(id(p) for p in gpt.gpt.parameters())
    
    param_groups = [
        {'params': list(gpt.mel_embedding.parameters()), 'lr': 1e-3, 'name': 'mel_embedding'},
        {'params': list(gpt.text_embedding.parameters()), 'lr': 1e-3, 'name': 'text_embedding'},
        {'params': list(gpt.gpt.parameters()), 'lr': 1e-6, 'name': 'gpt'},
        {
            'params': [
                param for param in gpt.parameters()
                if param.requires_grad and
                id(param) not in mel_embedding_params and
                id(param) not in text_embedding_params and
                id(param) not in gpt_params
            ],
            'lr': 1e-5,  
            'name': 'others'
        }
    ]
    
    load_checkpoint(gpt, args.gpt_checkpoint)
    if args.enable_ddp:
        gpt = torch.nn.parallel.DistributedDataParallel(gpt, device_ids=[local_rank])
   
    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.2)
    
    # dataset = zoeng_indextts_dataset()
    dataset = UNAL_yue_dataset()
    print("Dataset length: ", len(dataset))
    
    if args.enable_ddp:
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, collate_fn=collate_fn, 
            num_workers=args.num_workers, prefetch_factor=args.prefetch_factor, shuffle=False,
            sampler=DistributedSampler(dataset), # Use the Distributed Sampler here.
        )
    else:
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, collate_fn=collate_fn, 
            num_workers=args.num_workers, prefetch_factor=args.prefetch_factor, shuffle=False,
        )
    
    date = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    if enable_logging:
        if args.enable_ddp:
            if is_main_process():
                writer = SummaryWriter(log_dir=f"{args.log_dir}/{date}")
            else:
                writer = None
        else:
            writer = SummaryWriter(log_dir=f"{args.log_dir}/{date}")
    else:
        writer = None
        
    iteration = 0
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        loss_text_sum, loss_mel_sum, loss_total_sum = 0.0, 0.0, 0.0
        optimizer.zero_grad()
        
        if args.enable_ddp:
            data_loader.sampler.set_epoch(epoch)
        
        for batch in tqdm(data_loader, ncols=int(shutil.get_terminal_size().columns/2 - 10)):
            audio_codes = extractor.mel_to_codes(batch["raw_mel"]).to(device)
            text_codes = batch["text"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            wav_lengths = batch["wav_lengths"].to(device)
            cond_mel_lengths = batch["cond_lens"].to(device)
            speech_conditioning_latent = batch["conditioning"].to(device)

            loss_text, loss_mel, mel_logits = gpt.forward(
                speech_conditioning_latent=speech_conditioning_latent,
                text_inputs=text_codes,
                text_lengths=text_lengths,
                mel_codes=audio_codes,
                wav_lengths=wav_lengths,
                cond_mel_lengths=cond_mel_lengths.squeeze(-1),
            )
            
            # ipdb.set_trace()
            loss = 0.1 * loss_text + 0.9 * loss_mel
            loss = loss / grad_accumulation_steps
            loss.backward()
            
            # accumulate gradients
            if (iteration+1) % grad_accumulation_steps == 0 :
                optimizer.step()
                optimizer.zero_grad()
        
            loss_text_sum += loss_text.item()
            loss_mel_sum += loss_mel.item()
            loss_total_sum += loss.item()

            if enable_logging:
                if args.enable_ddp:
                    if is_main_process():
                        writer.add_scalar("Loss_Iter/Text", loss_text.item(), iteration)
                        writer.add_scalar("Loss_Iter/Mel", loss_mel.item(), iteration)
                        writer.add_scalar("Loss_Iter/Total", loss.item(), iteration)
                else:
                    writer.add_scalar("Loss_Iter/Text", loss_text.item(), iteration)
                    writer.add_scalar("Loss_Iter/Mel", loss_mel.item(), iteration)
                    writer.add_scalar("Loss_Iter/Total", loss.item(), iteration)

            iteration += 1
        
        scheduler.step()

        if enable_logging:
            if args.enable_ddp:
                if is_main_process():
                    writer.add_scalar("Loss_Epoch/Text", loss_text_sum / len(data_loader), epoch)
                    writer.add_scalar("Loss_Epoch/Mel", loss_mel_sum / len(data_loader), epoch)
                    writer.add_scalar("Loss_Epoch/Total", loss_total_sum / len(data_loader), epoch)
                    
                    print("Loss Text: ", loss_text_sum / len(data_loader))
                    print("Loss Mel: ", loss_mel_sum / len(data_loader))
                    print("Loss Total: ", loss_total_sum / len(data_loader))
            else:
                writer.add_scalar("Loss_Epoch/Text", loss_text_sum / len(data_loader), epoch)
                writer.add_scalar("Loss_Epoch/Mel", loss_mel_sum / len(data_loader), epoch)
                writer.add_scalar("Loss_Epoch/Total", loss_total_sum / len(data_loader), epoch)
            
                print("Loss Text: ", loss_text_sum / len(data_loader))
                print("Loss Mel: ", loss_mel_sum / len(data_loader))
                print("Loss Total: ", loss_total_sum / len(data_loader))
        
        if (epoch+1) % save_epochs == 0 or epoch == 0:
            if args.enable_ddp:
                if is_main_process():
                    checkpoint_path = os.path.join(save_checkpoint, f"gpt_freeze_yue_epoch_{epoch+1}.pth")
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': gpt.module.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                    }, checkpoint_path)
                    print(f"Checkpoint saved at {checkpoint_path}")
            else:
                checkpoint_path = os.path.join(save_checkpoint, f"gpt_freeze_yue_epoch_{epoch+1}.pth")
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': gpt.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }, checkpoint_path)
                print(f"Checkpoint saved at {checkpoint_path}")

    if enable_logging:
        if args.enable_ddp:
            if is_main_process():
                writer.close()
        else:
            writer.close()
            
    if args.enable_ddp:
        cleanup_ddp()



   
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train IndexTTS model')
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training')
    parser.add_argument('--grad_accumulation_steps', type=int, default=64, help='Gradient accumulation steps')
    parser.add_argument('--save_checkpoint', type=str, default="checkpoints", help='Directory to save checkpoints')
    parser.add_argument('--save_epochs', type=int, default=5, help='Save checkpoint every N epochs')
    parser.add_argument('--enable_logging', action='store_true', default=True, help='Enable tensorboard logging')
    parser.add_argument('--cfg_path', type=str, default="checkpoints/config_yue.yaml", help='Path to config file')
    parser.add_argument('--dvae_path', type=str, default="checkpoints/dvae.pth", help='Path to DVAE checkpoint')
    parser.add_argument('--gpt_checkpoint', type=str, default="checkpoints/gpt_yue.pth", help='Path to GPT checkpoint')
    parser.add_argument('--log_dir', type=str, default="logs_yue_indextts", help='Directory for tensorboard logs')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of data loader workers')
    parser.add_argument('--prefetch_factor', type=int, default=8, help='Data loader prefetch factor')
    parser.add_argument('--enable_ddp', action='store_true', default=True, help='Enable DDP')
    
    args = parser.parse_args()
    
    # 打印训练参数
    print("=" * 30)
    print("IndexTTS 训练参数配置")
    print("=" * 30)
    print(f"训练轮数 (epochs): {args.epochs}")
    print(f"批次大小 (batch_size): {args.batch_size}")
    print(f"梯度累积步数 (grad_accumulation_steps): {args.grad_accumulation_steps}")
    print(f"保存检查点目录 (save_checkpoint): {args.save_checkpoint}")
    print(f"保存频率 (save_epochs): 每 {args.save_epochs} 轮")
    print(f"启用日志 (enable_logging): {args.enable_logging}")
    print(f"配置文件路径 (cfg_path): {args.cfg_path}")
    print(f"DVAE检查点路径 (dvae_path): {args.dvae_path}")
    print(f"GPT检查点路径 (gpt_checkpoint): {args.gpt_checkpoint}")
    print(f"日志目录 (log_dir): {args.log_dir}")
    print(f"数据加载器工作进程数 (num_workers): {args.num_workers}")
    print(f"数据预取因子 (prefetch_factor): {args.prefetch_factor}")
    print("=" * 30)
    print()
    
    main(args)

        