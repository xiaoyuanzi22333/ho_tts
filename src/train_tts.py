import argparse
import json
import math
import os
import sys
from pathlib import Path

import accelerate
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.base_model import AGTTSModel, AGTTSConfig
from src.cached_dataset import CachedTTSDataset, collate_fn
try:
    from src.ho_model.utils.config import load_config
except ImportError:
    from src_qt.ho_model.utils.config import load_config



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config/train.yaml"))
    parser.add_argument("--resume", help="checkpoint 目录内的 training_state 目录")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    model_type = cfg.get("model_type", "traditional")
    if model_type == "hybrid":
        from src.hybrid_model import HybridTTSModel, HybridTTSConfig
        model_cls, config_cls = HybridTTSModel, HybridTTSConfig
    elif model_type == "loop":
        from src.loop_model import LoopTTSModel, LoopTTSConfig
        model_cls, config_cls = LoopTTSModel, LoopTTSConfig
    elif model_type == "traditional":
        model_cls, config_cls = AGTTSModel, AGTTSConfig
    else:
        raise ValueError(f"未知 model_type：{model_type}")
    # 相对路径从项目根目录解析；绝对路径和 ~/ 保持原位。
    for key in ("model_config", "data_manifest", "log_dir"):
        path = Path(str(cfg[key])).expanduser()
        cfg[key] = str(path if path.is_absolute() else ROOT / path)
    accelerator = accelerate.Accelerator(mixed_precision=cfg.precision,
        gradient_accumulation_steps=cfg.accum_steps, step_scheduler_with_optimizer=False,
        dataloader_config=accelerate.DataLoaderConfiguration(use_seedable_sampler=True, data_seed=cfg.seed))
    accelerate.utils.set_seed(cfg.seed)
    mode = cfg.get("dataset_mode", "online")
    cached = mode in ("cached", "bznsyp")
    if mode == "bznsyp":
        from src.bznsyp_dataset import BZNSYPDataset
        dataset_cls = BZNSYPDataset
    elif mode == "cached":
        dataset_cls = CachedTTSDataset
    elif mode == "online":
        from src.dataset import TTSDataset
        dataset_cls = TTSDataset
    else:
        raise ValueError(f"未知 dataset_mode：{mode}")
    if cfg.num_workers != 0 and not cached:
        raise ValueError("在线 codec 提取要求 num_workers=0")
    model_cfg = load_config(cfg.model_config, config_cls)
    subsets = tuple(cfg.data_subsets) if "data_subsets" in cfg else ("Premium", "Basic")
    train_data = dataset_cls(cfg.data_manifest, "train", device=accelerator.device,
                            max_length=model_cfg.pos_config.max_len, subsets=subsets)
    val_data = train_data.subset("val")
    if not len(train_data) or not len(val_data):
        raise ValueError("训练集/验证集为空，请调整预处理的 val-percent 或样本数")
    model_cfg.vocab_size = len(train_data.tokenizer)
    if args.resume:
        saved = torch.load(Path(args.resume).parent / "model.pth", map_location="cpu", weights_only=True)
        if saved["tokenizer"] != train_data.tokenizer.state_dict() or saved["preprocessing"] != train_data.metadata:
            raise ValueError("续训的数据清单、前处理或 tokenizer 与 checkpoint 不一致")
        if OmegaConf.to_container(OmegaConf.structured(model_cfg)) != saved["config"]:
            raise ValueError("续训模型配置与 checkpoint 不一致")
    model = model_cls(config=model_cfg)
    kwargs = dict(batch_size=cfg.batch_size, collate_fn=collate_fn, num_workers=cfg.num_workers,
                  pin_memory=cached, persistent_workers=cached and cfg.num_workers > 0)
    if cfg.num_workers > 0:
        kwargs["prefetch_factor"] = cfg.get("prefetch_factor", 2)
    train_loader = DataLoader(train_data, shuffle=cfg.get("shuffle", True), **kwargs)
    val_loader = DataLoader(val_data, shuffle=False, **kwargs)
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if param.ndim < 2 or "embedding" in name else decay).append(param)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    def lr_factor(step):
        if step < cfg.warmup_steps:
            return (step + 1) / max(cfg.warmup_steps, 1)
        progress = min(1.0, (step - cfg.warmup_steps) / max(cfg.get("lr_schedule_steps", cfg.max_steps) - cfg.warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, val_loader)
    progress = {"step": 0, "epoch": 0, "batch": 0}
    if args.resume:
        accelerator.load_state(args.resume)
        progress.update(json.loads((Path(args.resume).parent / "progress.json").read_text()))
    log_dir = Path(cfg.log_dir)
    if not args.resume and (log_dir / "checkpoint-last").exists():
        raise FileExistsError("已有训练结果，请使用 --resume 或新的 log_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = SummaryWriter(str(log_dir)) if accelerator.is_main_process else None
    if accelerator.is_main_process:
        OmegaConf.save(cfg, log_dir / "train.yaml")
        print(f"parameters={sum(p.numel() for p in model.parameters()):,}, train={len(train_data)}, val={len(val_data)}")

    @torch.no_grad()
    def evaluate():
        model.eval()
        totals = torch.zeros(4, device=accelerator.device, dtype=torch.float64)
        for index, batch in enumerate(val_loader):
            if index >= cfg.val_batches:
                break
            with accelerator.autocast():
                result = model(batch["phone_token"], batch["audio_token"], batch["speaker_embedding"])
            nt = sum(len(x) - 1 for x in batch["phone_token"])
            na = sum(len(x) + 1 for x in batch["audio_token"])
            totals += torch.stack([result["text_loss"].double()*nt, result["audio_loss"].double()*na,
                                   totals.new_tensor(nt), totals.new_tensor(na)])
        totals = accelerator.reduce(totals, reduction="sum")
        if logger:
            logger.add_scalar("val/text_loss", (totals[0]/totals[2]).item(), progress["step"])
            logger.add_scalar("val/audio_loss", (totals[1]/totals[3]).item(), progress["step"])
        # 在主进程做固定留出句子的自由生成，不把 teacher forcing 当合成效果。
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            raw = accelerator.unwrap_model(model)
            item = val_data[0]
            device = accelerator.device
            with accelerator.autocast():
                codes, ended = raw.generate(item["phone_token"].tolist(), item["speaker_embedding"].to(device),
                                            max_new_tokens=cfg.eval_max_tokens, temperature=0)
            torch.save({"text": item["text"], "codes": codes, "ended": ended}, log_dir / "val_generated.pt")
            print(f"val generation: {len(codes)} tokens, EOS={ended}, text={item['text']}")
        accelerator.wait_for_everyone()
        model.train()

    def save_checkpoint():
        folder = log_dir / "checkpoint-last"
        folder.mkdir(exist_ok=True)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            raw = accelerator.unwrap_model(model)
            payload = {"version": 2, "model": accelerator.get_state_dict(model),
                       "config": OmegaConf.to_container(OmegaConf.structured(raw.config)),
                       "tokenizer": train_data.tokenizer.state_dict(), "preprocessing": train_data.metadata}
            torch.save(payload, folder / "model.tmp")
            os.replace(folder / "model.tmp", folder / "model.pth")
            (folder / "progress.json").write_text(json.dumps(progress))
        accelerator.save_state(str(folder / "training_state"))
        accelerator.wait_for_everyone()

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(progress["epoch"], cfg.max_epochs):
        model.train()
        train_loader.set_epoch(epoch)
        start_batch = progress["batch"] if epoch == progress["epoch"] else 0
        iterator = accelerator.skip_first_batches(train_loader, start_batch) if start_batch else train_loader
        for batch_idx, batch in enumerate(tqdm(iterator, disable=not accelerator.is_main_process), start=start_batch):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    result = model(batch["phone_token"], batch["audio_token"], batch["speaker_embedding"])
                accelerator.backward(result["loss"])
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                if accelerator.sync_gradients:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.update(epoch=epoch, batch=batch_idx + 1)
            if not accelerator.sync_gradients:
                continue
            progress["step"] += 1
            values = torch.stack([result[k].detach() for k in ["loss", "text_loss", "audio_loss"]])
            values = accelerator.reduce(values, reduction="mean")
            if logger:
                for name, value in zip(["loss", "text_loss", "audio_loss"], values):
                    logger.add_scalar("train/" + name, value.item(), progress["step"])
                logger.add_scalar("train/lr", scheduler.get_last_lr()[0], progress["step"])
            if progress["step"] % cfg.eval_steps == 0:
                evaluate()
            if progress["step"] % cfg.save_steps == 0 or progress["step"] >= cfg.max_steps:
                save_checkpoint()
            if progress["step"] >= cfg.max_steps:
                break
        if progress["step"] >= cfg.max_steps:
            break
        progress.update(epoch=epoch + 1, batch=0)
    evaluate()
    save_checkpoint()
    if logger:
        logger.close()
    accelerator.end_training()


if __name__ == "__main__":
    main()
