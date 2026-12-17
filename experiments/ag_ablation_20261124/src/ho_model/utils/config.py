from dataclasses import dataclass, field
from pathlib import Path
from typing import Type, TypeVar

from omegaconf import OmegaConf


@dataclass
class RoPE_V0Config:
    dim: int = 128
    base: int = 10000
    max_len: int = 2048


@dataclass
class AttentionConfig:
    in_dim: int = 1024
    head_num: int = 16    # Qwen3-0.6B: num_attention_heads
    head_dim: int = 128  # Qwen3-0.6B: head_dim


@dataclass
class TransformerConfig:
    input_dim: int = 1024   # Qwen3-0.6B: hidden_size (跟attention的in_dim一致)
    hidden_dim: int = 3072  # Qwen3-0.6B: intermediate_size
    attention_config: AttentionConfig = field(default_factory=AttentionConfig)


@dataclass
class Qwen3_06BConfig:
    vocab_size: int = 151936
    embedding_dim: int = 1024  # Qwen3-0.6B: hidden_size
    num_layers: int = 28       # Qwen3-0.6B: num_hidden_layers
    num_checkpoints: int = 1    # Qwen3-0.6B: num_checkpoint_layers (train only) 
    pos_config: RoPE_V0Config = field(default_factory=RoPE_V0Config)
    transformer_config: TransformerConfig = field(default_factory=TransformerConfig)


@dataclass
class TrainConfig:
    batch_size: int = 4
    lr_rate: float = 5e-4
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    max_steps: int = 40000
    log_per_steps: int = 100
    warmup_start_factor: float = 0.01
    log_dir: str = "ho_logs"
    data_dir: str = "data/fineweb-edu-10BT/sample/10BT"


@dataclass
class TrainAgImgConfig:
    batch_size: int = 16
    lr_rate: float = 5e-4
    max_grad_norm: float = 1.0
    epochs: int = 300
    save_ckpt_epoch: int = 10
    log_dir: str = "ho_logs_ag_img"
    data_dir: str = "ae/data/thumbnails128x128"
    vqvae_ckpt: str = "ae/ckpt/vqvae.pt"
    vqvae_out_ch: int = 64
    vqvae_num_codes: int = 1024
    num_workers: int = 4


T = TypeVar("T")


def load_config(path: str | Path, schema: Type[T]) -> T:
    """Load YAML into a dataclass, validated against `schema` defaults/types."""
    schema_cfg = OmegaConf.structured(schema)
    file_cfg = OmegaConf.load(path)
    merged = OmegaConf.merge(schema_cfg, file_cfg)
    return OmegaConf.to_object(merged)
