import torch
import shutil

from torch.utils.data import DistributedSampler
from indextts.utils.checkpoint import load_checkpoint
torch.multiprocessing.set_start_method('spawn', force=True)
import sys
import os
import ipdb
from torch.utils.tensorboard import SummaryWriter
import logging
logging.basicConfig(level=logging.WARNING)
from indextts.gpt.model import UnifiedVoice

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

from dataset import Emilia_indextts_dataset, UNAL_zh_dataset, zoeng_indextts_dataset, collate_fn
import argparse

cfg_path = "checkpoints/config.yaml"
dvae_path = "checkpoints/dvae.pth"

punctuation = ["!", "?", "…", ",", ".", ","]  # @是SP停顿
punctuation.append("-")


device = "cuda" if torch.cuda.is_available() else "cpu"


class AudioFeatureExtractor:
    """Class to handle audio feature extraction."""

    def __init__(self, cfg_path, dvae_path, sample_rate=24000):
        self.cfg = OmegaConf.load(cfg_path)
        self.dvae = DiscreteVAE(**self.cfg.vqvae).to(device)
        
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
        audio = audio.to(device)
        mel = self.mel_extractor(audio)
        codes = self.dvae.get_codebook_indices(mel)
        return codes

    
    def mel_to_codes(self, mel):
        """Convert mel spectrogram to discrete codes."""
        mel = mel.to(device)
        codes = self.dvae.get_codebook_indices(mel)
        return codes



def main(args):
    
    if args.enable_ddp:
        torch.distributed.init_process_group(backend="nccl")
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        print(f"Rank {rank} of {world_size} devices")
    
    epochs = args.epochs
    batch_size = args.batch_size
    grad_accumulation_steps = args.grad_accumulation_steps
    save_checkpoint = args.save_checkpoint
    save_epochs = args.save_epochs
    
    extractor = AudioFeatureExtractor(cfg_path, dvae_path, sample_rate=24000)
    gpt = UnifiedVoice(**OmegaConf.load(cfg_path).gpt).to(device)
    if args.enable_ddp:
        gpt = torch.nn.parallel.DistributedDataParallel(gpt, device_ids=[rank])
    load_checkpoint(gpt, "checkpoints/gpt.pth")
    optimizer = torch.optim.Adam(gpt.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.2)

    if args.language == "zh":
        UNAL_zh_root_path = "/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Wenet_tts/WenetSpeech4TTS/Premium/"
        dataset = UNAL_zh_dataset(UNAL_zh_root_path)
    elif args.language == "en":
        Emilia_root = "/home/jovyan/work/huangbaixiang/Emilia_dataset/output0_good_sample.csv"
        dataset = Emilia_indextts_dataset(Emilia_root)
    elif args.language == "yue":
        dataset = zoeng_indextts_dataset()
        
    print("Dataset length: ", len(dataset))
    
    if args.enable_ddp:
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, collate_fn=collate_fn, 
            num_workers=8, prefetch_factor=8, shuffle=False,
            sampler=DistributedSampler(dataset), # Use the Distributed Sampler here.
        )
    else:
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, collate_fn=collate_fn, 
            num_workers=8, prefetch_factor=8, shuffle=False,
        )
    
    date = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

    if args.enable_logging and rank == 0:
        writer = SummaryWriter(log_dir=f"logs_{args.language}_indextts/{date}")
    else:
        writer = None
        
    iteration = 0
    
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        loss_text_sum, loss_mel_sum, loss_total_sum = 0.0, 0.0, 0.0
        optimizer.zero_grad()
        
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
            
            if (iteration+1) % grad_accumulation_steps == 0 :
                optimizer.step()
                optimizer.zero_grad()
        
            loss_text_sum += loss_text.item()
            loss_mel_sum += loss_mel.item()
            loss_total_sum += loss.item()

            if writer is not None:
                writer.add_scalar("Loss_Iter/Text", loss_text.item(), iteration+1)
                writer.add_scalar("Loss_Iter/Mel", loss_mel.item(), iteration+1)
                writer.add_scalar("Loss_Iter/Total", loss.item(), iteration+1)
            iteration += 1
        
        scheduler.step()

        if writer is not None:
            writer.add_scalar("Loss_Epoch/Text", loss_text_sum / len(data_loader), epoch+1)
            writer.add_scalar("Loss_Epoch/Mel", loss_mel_sum / len(data_loader), epoch+1)
            writer.add_scalar("Loss_Epoch/Total", loss_total_sum / len(data_loader), epoch+1)
        
        print("Loss Text: ", loss_text_sum / len(data_loader))
        print("Loss Mel: ", loss_mel_sum / len(data_loader))
        print("Loss Total: ", loss_total_sum / len(data_loader))
        # exit()
        
        if ((epoch+1) % save_epochs == 0 or epoch == 0) and rank == 0:
            checkpoint_path = os.path.join(save_checkpoint, f"gpt_test_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': gpt.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, checkpoint_path)
            print(f"Checkpoint saved at {checkpoint_path}")

    if writer is not None:
        writer.close()


   
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", type=str, choices=["zh", "en", "yue"], default="zh", help="Dataset")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--grad_accumulation_steps", type=int, default=64, help="Gradient accumulation steps")
    parser.add_argument("--save_checkpoint", type=str, default="checkpoints", help="Save checkpoint")
    parser.add_argument("--save_epochs", type=int, default=5)
    parser.add_argument("--enable_logging", action="store_true", help="Enable logging", default=True)
    parser.add_argument("--enable_ddp", action="store_true", help="Enable ddp", default=True)
    args = parser.parse_args()
    
    main(args)