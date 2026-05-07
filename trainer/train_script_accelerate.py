import torch
from accelerate import Accelerator
import shutil

torch.multiprocessing.set_start_method('spawn', force=True)
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from indextts.utils.checkpoint import load_checkpoint
import ipdb
import argparse
from torch.utils.tensorboard import SummaryWriter
import logging
logging.basicConfig(level=logging.WARNING)
from indextts.gpt.model import UnifiedVoice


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

from dataset import Emilia_indextts_dataset, UNAL_JP_dataset_ASMR_archive, UNAL_JP_dataset_combined_dataset, UNAL_MINNAN_dataset, UNAL_Malaysia_dataset, UNAL_Special_dataset_HOHO, UNAL_Special_dataset_HOHO_V2, UNAL_yue_dataset_V2, WeNet_Speech_ZH_dataset, zoeng_indextts_dataset, UNAL_JP_dataset, collate_fn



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




def train_all_embedding(gpt: UnifiedVoice):
    # 冻结perceiver_encoder和conditioning_encoder
    # 微调mel_embedding, text_embedding, mel_head, text_head
    # 微调gpt
    for params in gpt.perceiver_encoder.parameters():
        params.requires_grad = False
    for params in gpt.conditioning_encoder.parameters():
        params.requires_grad = False
    
    mel_embedding_params = set(id(p) for p in gpt.mel_embedding.parameters())
    text_embedding_params = set(id(p) for p in gpt.text_embedding.parameters())
    mel_head_params = set(id(p) for p in gpt.mel_head.parameters())
    text_head_params = set(id(p) for p in gpt.text_head.parameters())
    gpt_params = set(id(p) for p in gpt.gpt.parameters())
    
    param_groups = [
        {'params': list(gpt.mel_embedding.parameters()), 'lr': 1e-4, 'name': 'mel_embedding'},
        {'params': list(gpt.text_embedding.parameters()), 'lr': 1e-4, 'name': 'text_embedding'},
        {'params': list(gpt.mel_head.parameters()), 'lr': 1e-4, 'name': 'mel_head'},
        {'params': list(gpt.text_head.parameters()), 'lr': 1e-4, 'name': 'text_head'},
        {'params': list(gpt.gpt.parameters()), 'lr': 1e-7, 'name': 'gpt'},
        {
            'params': [
                param for param in gpt.parameters()
                if param.requires_grad and
                id(param) not in mel_embedding_params and
                id(param) not in text_embedding_params and
                id(param) not in gpt_params and
                id(param) not in mel_head_params and
                id(param) not in text_head_params
            ],
            'lr': 1e-8,  
            'name': 'others'
        }
    ]
    
    return param_groups







# text_embedding 只训练后半段时，前 N 行在 step 前通过置零梯度实现“冻结”
TEXT_EMBEDDING_FREEZE_UPTO = 12000


def train_part_embedding(gpt: UnifiedVoice):
    # 微调mel_embedding, text_embedding, mel_head, text_head
    # 冻结perceiver_encoder和conditioning_encoder
    # text_embedding 只训练 [TEXT_EMBEDDING_FREEZE_UPTO:]：整块保持 requires_grad=True，
    # 在 optimizer.step() 前把 weight.grad[:TEXT_EMBEDDING_FREEZE_UPTO] 置零，否则对 view 设 requires_grad 不会让原参数可训练
    for params in gpt.perceiver_encoder.parameters():
        params.requires_grad = False
    for params in gpt.conditioning_encoder.parameters():
        params.requires_grad = False

    # 整块可训练，冻结前 12000 行通过训练循环里 zero 对应梯度实现
    param_groups = [
        {'params': list(gpt.mel_embedding.parameters()), 'lr': 1e-4, 'name': 'mel_embedding'},
        {'params': list(gpt.text_embedding.parameters()), 'lr': 1e-4, 'name': 'text_embedding'},
        {'params': list(gpt.mel_head.parameters()), 'lr': 1e-4, 'name': 'mel_head'},
        {'params': list(gpt.text_head.parameters()), 'lr': 1e-4, 'name': 'text_head'},
    ]

    return param_groups


def zero_frozen_text_embedding_grad(model, freeze_up_to=TEXT_EMBEDDING_FREEZE_UPTO):
    """在 optimizer.step() 前调用：把 text_embedding.weight 前 freeze_up_to 行的梯度置零，实现只训练后半段。"""
    if not hasattr(model, "text_embedding"):
        return
    w = model.text_embedding.weight
    if w.grad is not None and w.grad.shape[0] > freeze_up_to:
        w.grad[:freeze_up_to] = 0





   
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train IndexTTS model')
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--scheduler_step', type=int, default=40, help='Scheduler size')
    parser.add_argument('--scheduler_gamma', type=float, default=0.2, help='Scheduler gamma')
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
    # parser.add_argument('--train_type', type=str, default="all", help='Train type: all, part')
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
    
    epochs = args.epochs
    batch_size = args.batch_size
    grad_accumulation_steps = args.grad_accumulation_steps
    save_checkpoint = args.save_checkpoint
    save_epochs = args.save_epochs
    enable_logging = args.enable_logging
    cfg_path = args.cfg_path
    dvae_path = args.dvae_path
    scheduler_step = args.scheduler_step
    scheduler_gamma = args.scheduler_gamma
    train_type = "all"
    
    
    if not os.path.exists(save_checkpoint):
        os.makedirs(save_checkpoint, exist_ok=True)
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir, exist_ok=True)
        
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accumulation_steps,
        mixed_precision="bf16",
    )

    extractor = AudioFeatureExtractor(cfg_path, dvae_path, sample_rate=24000)
    
    gpt = UnifiedVoice(**OmegaConf.load(cfg_path).gpt).to(device)
    load_checkpoint(gpt, args.gpt_checkpoint)
   
    
    if train_type == "all":
        param_groups = train_all_embedding(gpt)
    elif train_type == "part":
        param_groups = train_part_embedding(gpt)
    else:
        raise ValueError(f"Invalid train type: {train_type}")
    
    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)
    
    # dataset = zoeng_indextts_dataset()
    # dataset = UNAL_yue_dataset_V2(
    #     meta_file="Filtered_Results_with_audio_duration_and_split.csv"
    # )
    
    # dataset = UNAL_JP_dataset(
    #     root_path="/home/jovyan/work/zhengbolin/Youtube_cantonese_datasets_pipeline/Japanese_Datasets/Tidy_v4", 
    #     meta_file="combined_metadata_cleaned_with_speaker_20251117_with_similarity_filtered.csv",
    # )
    # dataset_combined = UNAL_JP_dataset_combined_dataset(
    #     root_path="/home/jovyan/work/huangbaixiang/Japanese_dataset/combined-japanese",
    #     meta_folder="data_meta",
    #     use_crop=True
    # )
    # dataset_asmr = UNAL_JP_dataset_ASMR_archive(
    #     root_path="/home/jovyan/work/huangbaixiang/Japanese_dataset/ASMR-Archive-Processed",
    #     meta_folder="2022-08-meta",
    #     use_crop=True,
    #     use_nsfw=True
    # )
    
    # dataset = UNAL_Special_dataset_HOHO_V2(
    #     root_path="/home/jovyan/work/huangbaixiang/xvideo",
    #     meta_file="json_file_v1_0304_transformed_filtered.json",
    #     prompt_folder="prompt_seg_v1_0304",
        
    #     # meta_file="json_file_v1_0206_transformed_filtered.json",
    #     # prompt_folder="prompt_seg_v1_0206",
        
    #     # meta_file="json_file_v1_0120_transformed_filtered.json",
    #     # prompt_folder="prompt_seg_v1_0120",
    #     use_crop=True,
    #     enable_concat_cond=True
    # )
    
    dataset = UNAL_Malaysia_dataset(
        root_path = "/home/jovyan/work/huangbaixiang/malaysia_data",
        meta_file = "meta_data.csv",
        use_crop = True,
        seed = 91
    )
    
    # dataset_zh = WeNet_Speech_ZH_dataset(
    #     use_crop = True,
    #     top_n = 100
    # )
    
    # dataset = torch.utils.data.ConcatDataset([dataset, dataset_zh])
    
    
    
    
    # dataset = torch.utils.data.ConcatDataset([dataset, dataset_combined, dataset_asmr])
    
    print("Dataset length: ", len(dataset)) 
    
    
    # 注意这里改了shuffle的判定
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate_fn, 
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor, shuffle=True,
    )
    
    # data_loader = torch.utils.data.DataLoader(
    #     subdataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False,
    # )
    
    # use accelerate to prepare the model, optimizer, data loader and scheduler
    gpt, optimizer, data_loader, scheduler = accelerator.prepare(gpt, optimizer, data_loader, scheduler)
    
    date = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    run_dir = os.path.join(args.log_dir, date)
    if accelerator.is_main_process:
        os.makedirs(run_dir, exist_ok=True)
        script_copy_path = os.path.join(run_dir, os.path.basename(__file__))
        shutil.copy2(__file__, script_copy_path)
        print(f"Copied training script to {script_copy_path}")
    if enable_logging and accelerator.is_main_process:
        writer = SummaryWriter(log_dir=run_dir)
    else:
        writer = None

    iteration = 0
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        loss_text_sum, loss_mel_sum, loss_total_sum = 0.0, 0.0, 0.0
        for batch in tqdm(data_loader, ncols=int(shutil.get_terminal_size().columns/2 - 10)):
            if batch is None:
                continue
            
            audio_codes = extractor.mel_to_codes(batch["raw_mel"]).to(device)
            text_codes = batch["text"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            wav_lengths = batch["wav_lengths"].to(device)
            cond_mel_lengths = batch["cond_lens"].to(device)
            speech_conditioning_latent = batch["conditioning"].to(device)

            with accelerator.accumulate(gpt), accelerator.autocast():
                loss_text, loss_mel, mel_logits = gpt.forward(
                    speech_conditioning_latent=speech_conditioning_latent,
                    text_inputs=text_codes,
                    text_lengths=text_lengths,
                    mel_codes=audio_codes,
                    wav_lengths=wav_lengths,
                    cond_mel_lengths=cond_mel_lengths.squeeze(-1),
                )
                loss_text = loss_text.mean()
                loss_mel = loss_mel.mean()
                
                # ipdb.set_trace()
                loss = 0.1 * loss_text + 0.9 * loss_mel
                # loss = loss / grad_accumulation_steps
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    if train_type == "part":
                        zero_frozen_text_embedding_grad(accelerator.unwrap_model(gpt))
                    optimizer.step()
                    optimizer.zero_grad()
        
            loss_text_sum += loss_text.detach().item()
            loss_mel_sum += loss_mel.detach().item()
            loss_total_sum += loss.detach().item()

            if enable_logging and accelerator.is_main_process:
                writer.add_scalar("Loss_Iter/Text", loss_text.detach().item(), iteration)
                writer.add_scalar("Loss_Iter/Mel", loss_mel.detach().item(), iteration)
                writer.add_scalar("Loss_Iter/Total", loss.detach().item(), iteration)
            iteration += 1
        
        scheduler.step()

        if enable_logging and accelerator.is_main_process:
            writer.add_scalar("Loss_Epoch/Text", loss_text_sum / len(data_loader), epoch)
            writer.add_scalar("Loss_Epoch/Mel", loss_mel_sum / len(data_loader), epoch)
            writer.add_scalar("Loss_Epoch/Total", loss_total_sum / len(data_loader), epoch)
        
        if accelerator.is_main_process:
            print("Loss Text: ", loss_text_sum / len(data_loader))
            print("Loss Mel: ", loss_mel_sum / len(data_loader))
            print("Loss Total: ", loss_total_sum / len(data_loader))
        # exit()
        
        if (epoch+1) % save_epochs == 0 or epoch == 0 and accelerator.is_main_process:
            checkpoint_path = os.path.join(save_checkpoint, f"gpt_freeze_yue_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': accelerator.unwrap_model(gpt).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, checkpoint_path)
            print(f"Checkpoint saved at {checkpoint_path}")
            # accelerator.save_state(output_dir=save_checkpoint)
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': accelerator.unwrap_model(gpt).state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, "checkpoint_last.pth")
        print(f"Checkpoint saved at checkpoint_last.pth")

    if enable_logging and accelerator.is_main_process:
        writer.close()


        