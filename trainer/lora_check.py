import torch
from accelerate import Accelerator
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

from dataset import Emilia_indextts_dataset, UNAL_JP_dataset_ASMR_archive, UNAL_JP_dataset_combined_dataset, UNAL_MINNAN_dataset, UNAL_Special_dataset_HOHO, UNAL_Special_dataset_HOHO_V2, UNAL_yue_dataset_V2, WeNet_Speech_ZH_dataset, zoeng_indextts_dataset, UNAL_JP_dataset, collate_fn
from peft import LoraConfig, get_peft_model
from transformers.models.gpt2.modeling_gpt2 import GPT2Model

CFG_PATH = "checkpoints/config_hoho.yaml"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    model = UnifiedVoice(**OmegaConf.load(CFG_PATH).gpt).to(device)
    model.post_init_gpt2_config()
    base_model: GPT2Model = model.gpt
    Lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        # GPT2Model uses c_attn (fused QKV) and c_proj; not LLaMA-style q/k/v/o_proj.
        target_modules=["c_attn", "c_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, Lora_cfg)
    model.print_trainable_parameters()
    model.to(device)
    import ipdb; ipdb.set_trace()



if __name__ == "__main__":
    main()