import argparse
import shutil
from datetime import datetime
from pathlib import Path

import accelerate
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.ho_model.dataset.fineweb_edu import FineWebEduDataset
from src.ho_model.dataset.utils import collect_fn
from src.ho_model.model.qwen3_06b import Qwen3_06B
from src.ho_model.utils.config import TrainConfig, load_config

_CONFIG_DIR = Path(__file__).resolve().parent / "config"
_DEFAULT_TRAIN_YAML = _CONFIG_DIR / "train_qwen3_06b.yaml"
_DEFAULT_MODEL_YAML = _CONFIG_DIR / "qwen3_06b.yaml"
_TRAIN_SCRIPT_PATH = Path(__file__).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description="Hand-written Qwen3-0.6B pretrain")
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
    shutil.copy2(_TRAIN_SCRIPT_PATH, run_dir / "train_script.py")
    shutil.copy2(train_config_path, run_dir / train_config_path.name)
    shutil.copy2(model_config_path, run_dir / model_config_path.name)


def main():
    args = parse_args()
    train_config_path = Path(args.train_config).resolve()
    model_config_path = Path(args.model_config).resolve()
    train_cfg = load_config(train_config_path, TrainConfig)

    accelerator = accelerate.Accelerator()

    batch_size = train_cfg.batch_size
    lr_rate = train_cfg.lr_rate
    warmup_steps = train_cfg.warmup_steps
    max_grad_norm = train_cfg.max_grad_norm
    max_steps = train_cfg.max_steps // accelerator.num_processes
    log_per_steps = max(1, train_cfg.log_per_steps // accelerator.num_processes)
    cosine_steps = max_steps - warmup_steps

    # 每次 run 独立目录，方便对照配置
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(train_cfg.log_dir) / run_name
    if accelerator.is_main_process:
        snapshot_run_files(run_dir, train_config_path, model_config_path)
    accelerator.wait_for_everyone()

    model = Qwen3_06B(config_path=model_config_path)
    dataset = FineWebEduDataset(
        data_dir=train_cfg.data_dir,
        ddp_enabled=True,
        local_rank=accelerator.local_process_index,
        world_size=accelerator.num_processes,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collect_fn
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_rate)

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=train_cfg.warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_steps
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    writer = None
    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=str(run_dir))
        pbar = tqdm(enumerate(dataloader), total=max_steps)
    else:
        pbar = enumerate(dataloader)

    for idx, batch in pbar:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        output = model(input_ids, attention_mask)
        loss = torch.nn.functional.cross_entropy(
            output.view(-1, output.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )

        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if accelerator.is_main_process and writer is not None:
            if (idx + 1) % log_per_steps == 0:
                writer.add_scalar("loss", loss.item(), idx)

        if (idx + 1) % max_steps == 0:
            break

    if writer is not None:
        writer.close()
    accelerator.end_training()

    if accelerator.is_main_process:
        print(f"Training finished. logs/configs at: {run_dir}")


if __name__ == "__main__":
    main()
