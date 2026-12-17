import argparse
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import accelerate
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def _import_ae():
    """从旁边的 ae 仓库导入 HOVQVAE / thumbnail_reader。

    两个仓库顶层包都叫 `src`，而本仓库有 `src/__init__.py`，Python 会始终命中
    这边的 `src`。导入期间先把本仓库根目录从 sys.path 拿掉，导入后再恢复。
    """
    qt_root = Path(__file__).resolve().parents[2]
    ae_root = qt_root / "ae"

    def is_qt_root(entry: str) -> bool:
        if entry in ("", "."):
            return Path.cwd().resolve() == qt_root
        try:
            return Path(entry).resolve() == qt_root
        except OSError:
            return False

    saved_path = list(sys.path)
    saved_src = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "src" or name.startswith("src.")
    }
    sys.path[:] = [str(ae_root), *[p for p in saved_path if not is_qt_root(p)]]
    try:
        from src.ae.vqvae import HOVQVAE
        from src.dataset.datareader import thumbnail_reader

        return HOVQVAE, thumbnail_reader
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("src", None)
        sys.modules.update(saved_src)


HOVQVAE, thumbnail_reader = _import_ae()

# from src.ho_model.model.qwen3_06b import Qwen3_06B as Qwen3
from src.ho_model.model.qwen3_post_norm import Qwen3PostNorm as Qwen3
from src.ho_model.utils.config import TrainAgImgConfig, load_config

_CONFIG_DIR = Path(__file__).resolve().parent / "config"
_DEFAULT_TRAIN_YAML = _CONFIG_DIR / "train_ag_img.yaml"
_DEFAULT_MODEL_YAML = _CONFIG_DIR / "qwen_agimg.yaml"
_TRAIN_SCRIPT_PATH = Path(__file__).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3 autoregressive image pretrain")
    parser.add_argument(
        "--train_config",
        type=str,
        default=str(_DEFAULT_TRAIN_YAML),
        help="path to training yaml",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default=str(_DEFAULT_MODEL_YAML),
        help="path to model yaml",
    )
    return parser.parse_args()


def snapshot_run_files(
    run_dir: Path,
    train_config_path: Path,
    model_config_path: Path,
):
    """Copy train script + both yamls next to tensorboard logs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_TRAIN_SCRIPT_PATH, run_dir / "train_ag_img.py")
    shutil.copy2(train_config_path, run_dir / train_config_path.name)
    shutil.copy2(model_config_path, run_dir / model_config_path.name)


def vqvae_quantize(vqvae, images):
    """比 get_codes_from_img 省显存：不做 (B, HW, n_codes, C) 的 repeat。"""
    z_e = vqvae.encoder(images)
    b, c, h, w = z_e.shape
    z_e = z_e.permute(0, 2, 3, 1).reshape(b, h * w, c)
    dist = torch.cdist(z_e, vqvae.codebook)
    return dist.argmin(dim=-1)


def encode_images_to_lm_batch(vqvae, images, bos_id, eos_id):
    """VQVAE 出 image token，再拼 BOS/EOS，做成 next-token 序列。"""
    with torch.no_grad():
        codes = vqvae_quantize(vqvae, images)
    codes = codes.long()
    bos = codes.new_full((codes.size(0), 1), bos_id)
    eos = codes.new_full((codes.size(0), 1), eos_id)
    input_ids = torch.cat([bos, codes], dim=1)
    labels = torch.cat([codes, eos], dim=1)
    seq_len = input_ids.size(1)
    causal_mask = torch.tril(
        torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.float32),
        diagonal=0,
    )
    return input_ids, labels, causal_mask


def build_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio=0.01):
    warmup_steps = max(1, min(warmup_steps, total_steps - 1))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(
    accelerator,
    model,
    vqvae,
    data_loader,
    optimizer,
    scheduler,
    bos_id,
    eos_id,
    max_grad_norm,
    stage="train",
):
    if stage == "train":
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    context = torch.enable_grad() if stage == "train" else torch.no_grad()
    show_pbar = accelerator.is_main_process
    with context:
        for images in tqdm(data_loader, disable=not show_pbar):
            input_ids, labels, causal_mask = encode_images_to_lm_batch(
                vqvae, images, bos_id, eos_id
            )
            output = model(input_ids, causal_mask)
            loss = torch.nn.functional.cross_entropy(
                output.view(-1, output.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            if stage == "train":
                optimizer.zero_grad()
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
            total_loss += loss.item()

    n = max(len(data_loader), 1)
    return {"loss": total_loss / n}


def main():
    args = parse_args()
    train_config_path = Path(args.train_config).resolve()
    model_config_path = Path(args.model_config).resolve()
    train_cfg = load_config(train_config_path, TrainAgImgConfig)

    accelerator = accelerate.Accelerator()

    batch_size = train_cfg.batch_size
    lr_rate = train_cfg.lr_rate
    max_grad_norm = train_cfg.max_grad_norm
    epochs = train_cfg.epochs
    save_ckpt_epoch = train_cfg.save_ckpt_epoch

    bos_id = train_cfg.vqvae_num_codes
    eos_id = train_cfg.vqvae_num_codes

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(train_cfg.log_dir) / run_name
    if accelerator.is_main_process:
        snapshot_run_files(run_dir, train_config_path, model_config_path)
    accelerator.wait_for_everyone()

    vqvae = HOVQVAE(out_ch=train_cfg.vqvae_out_ch, num_codes=train_cfg.vqvae_num_codes)
    ckpt = torch.load(train_cfg.vqvae_ckpt, map_location="cpu")
    vqvae.load_state_dict(ckpt["model"])
    vqvae.requires_grad_(False)
    vqvae.eval()
    vqvae.to(accelerator.device)

    model = Qwen3(config_path=model_config_path)
    if model.config.vocab_size <= bos_id:
        raise ValueError(
            f"vocab_size={model.config.vocab_size} 装不下 BOS/EOS id={bos_id}；"
            "需要 vocab_size == num_codes + 1（BOS/EOS 共用）或 + 2（分开）"
        )

    train_dataset = thumbnail_reader(data_path=train_cfg.data_dir, split="train")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )
    val_dataset = thumbnail_reader(data_path=train_cfg.data_dir, split="test")
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_rate)

    model, optimizer, train_loader, val_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader
    )

    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=warmup_steps, min_lr_ratio=1e-2
    )
    accelerator.print(
        f"steps/epoch={steps_per_epoch}, total_steps={total_steps}, warmup_steps={warmup_steps}"
    )

    writer = None
    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=str(run_dir))

    for epoch in range(epochs):
        accelerator.print(f"Epoch {epoch} / {epochs}")
        train_stats = run_epoch(
            accelerator,
            model,
            vqvae,
            train_loader,
            optimizer,
            scheduler,
            bos_id,
            eos_id,
            max_grad_norm,
            stage="train",
        )
        val_stats = run_epoch(
            accelerator,
            model,
            vqvae,
            val_loader,
            optimizer,
            scheduler,
            bos_id,
            eos_id,
            max_grad_norm,
            stage="val",
        )
        if accelerator.is_main_process and writer is not None:
            writer.add_scalar("train_loss", train_stats["loss"], epoch)
            writer.add_scalar("val_loss", val_stats["loss"], epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        if (epoch + 1) % save_ckpt_epoch == 0 or (epoch + 1) == epochs:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                ckpt_path = run_dir / f"epoch_{epoch + 1}.pt"
                accelerator.save(
                    {
                        "epoch": epoch + 1,
                        "model": accelerator.unwrap_model(model).state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    ckpt_path,
                )

    if writer is not None:
        writer.close()
    accelerator.end_training()

    if accelerator.is_main_process:
        print(f"Training finished. logs/configs at: {run_dir}")


if __name__ == "__main__":
    main()
