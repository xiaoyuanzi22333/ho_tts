import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

_QT_ROOT = Path(__file__).resolve().parents[2]
if str(_QT_ROOT) not in sys.path:
    sys.path.insert(0, str(_QT_ROOT))

from src.ho_model.model.qwen3_06b import Qwen3_06B
from src.ho_model.train_ag_img import HOVQVAE, encode_images_to_lm_batch, vqvae_quantize
from src.ho_model.utils.config import TrainAgImgConfig, load_config

_CONFIG_DIR = Path(__file__).resolve().parent / "config"
_DEFAULT_TRAIN_YAML = _CONFIG_DIR / "train_ag_img.yaml"
_DEFAULT_MODEL_YAML = _CONFIG_DIR / "qwen_agimg.yaml"
_LOG_DIR = _QT_ROOT / "ho_logs_ag_img"

# ---- 改这里 ----
CKPT = "ho_logs_ag_img/20260915_171401/epoch_10.pt"
TRAIN_CONFIG = ""  # 空=ckpt 同目录 snapshot，否则默认 yaml
MODEL_CONFIG = ""
DEVICE = "cuda:3"
NUM = 8
MODE = "sample"  # sample | recon | both
TEMPERATURE = 0.8  # 0=greedy
TOP_K = 32
SEED = 0
OUT_DIR = "ho_logs_ag_img/20260915_171401/infer_epoch_90_t08"
# ----------------


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (_QT_ROOT / path).resolve()


def find_latest_ckpt(log_dir: Path) -> Path:
    ckpts = sorted(log_dir.glob("*/epoch_*.pt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"no epoch_*.pt under {log_dir}")
    return ckpts[-1]


def pick_yaml(explicit: str, ckpt_dir: Path, snapshot_name: str, fallback: Path) -> Path:
    if explicit:
        return resolve_path(explicit)
    snap = ckpt_dir / snapshot_name
    if snap.is_file():
        return snap
    return fallback.resolve()


def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.float32))


def sample_next(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k > 0 and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1).squeeze(-1)


@torch.no_grad()
def generate_codes(
    model,
    bos_id: int,
    num_codes: int,
    num_tokens: int,
    batch_size: int,
    device: torch.device,
    temperature: float,
    top_k: int,
) -> torch.Tensor:
    ids = torch.full((batch_size, 1), bos_id, device=device, dtype=torch.long)
    for _ in tqdm(range(num_tokens), desc="generate"):
        mask = causal_mask(ids.size(1), device)
        logits = model(ids, mask)[:, -1, :num_codes]
        next_id = sample_next(logits, temperature, top_k)
        ids = torch.cat([ids, next_id.unsqueeze(1)], dim=1)
    return ids[:, 1:]


@torch.no_grad()
def decode_codes(vqvae, codes: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    codes = codes.clamp(0, vqvae.num_codes - 1)
    z_q = vqvae.codebook[codes]
    b, _, c = z_q.shape
    z_q = z_q.reshape(b, grid_h, grid_w, c).permute(0, 3, 1, 2).contiguous()
    return vqvae.decoder(z_q)


def to_uint8(img: torch.Tensor) -> np.ndarray:
    x = img.detach().float().cpu().clamp(-1, 1)
    return ((x + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()


def pad_stack(imgs: list[np.ndarray], axis: int, pad: int = 4) -> np.ndarray:
    gap = np.full_like(imgs[0], 255)
    gap = gap[:, :pad] if axis == 1 else gap[:pad]
    out = [imgs[0]]
    for im in imgs[1:]:
        out.extend([gap, im])
    return np.concatenate(out, axis=axis)


def save_rgb(path: Path, rgb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def load_test_images(data_dir: Path, num: int, device: torch.device) -> torch.Tensor:
    n_files = sum(1 for name in os.listdir(data_dir) if name.endswith(".png"))
    split_idx = int(n_files * 0.8)
    tensors = []
    for i in range(num):
        path = data_dir / f"{split_idx + i:05d}.png"
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensors.append(torch.from_numpy(rgb * 2.0 - 1.0).permute(2, 0, 1))
    return torch.stack(tensors, dim=0).to(device)


def strip_module_prefix(state: dict) -> dict:
    if any(k.startswith("module.") for k in state):
        return {k[len("module.") :]: v for k, v in state.items()}
    return state


def load_lm(model_config: Path, ckpt_path: Path, device: torch.device) -> tuple[Qwen3_06B, int]:
    model = Qwen3_06B(config_path=model_config)
    print(f"loading {ckpt_path} ({ckpt_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = strip_module_prefix(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint 和当前模型结构对不上（多半是旧 16 头 ckpt 配了新 yaml）。\n"
            f"  missing={list(missing)[:8]}\n"
            f"  unexpected={list(unexpected)[:8]}\n"
            "请用该 run 目录里 snapshot 的 qwen_agimg.yaml，或换一份新训练的 epoch_*.pt。"
        )
    model.to(device)
    model.eval()
    epoch = int(ckpt["epoch"]) if isinstance(ckpt, dict) and "epoch" in ckpt else -1
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded epoch={epoch}  params={n_params / 1e6:.1f}M", flush=True)
    return model, epoch


def main():
    torch.manual_seed(SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_path(CKPT) if CKPT else find_latest_ckpt(_LOG_DIR)
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    ckpt_dir = ckpt_path.parent
    train_yaml = pick_yaml(TRAIN_CONFIG, ckpt_dir, "train_ag_img.yaml", _DEFAULT_TRAIN_YAML)
    model_yaml = pick_yaml(MODEL_CONFIG, ckpt_dir, "qwen_agimg.yaml", _DEFAULT_MODEL_YAML)
    train_cfg = load_config(train_yaml, TrainAgImgConfig)

    bos_id = train_cfg.vqvae_num_codes
    num_codes = train_cfg.vqvae_num_codes
    data_dir = resolve_path(train_cfg.data_dir)
    vqvae_ckpt = resolve_path(train_cfg.vqvae_ckpt)
    out_dir = resolve_path(OUT_DIR) if OUT_DIR else ckpt_dir / f"infer_{ckpt_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"ckpt={ckpt_path}", flush=True)
    print(f"train_yaml={train_yaml}", flush=True)
    print(f"model_yaml={model_yaml}", flush=True)
    print(f"device={device}  out={out_dir}", flush=True)

    vqvae = HOVQVAE(out_ch=train_cfg.vqvae_out_ch, num_codes=num_codes)
    vq_ckpt = torch.load(vqvae_ckpt, map_location="cpu")
    vqvae.load_state_dict(vq_ckpt["model"] if "model" in vq_ckpt else vq_ckpt)
    vqvae.requires_grad_(False)
    vqvae.eval()
    vqvae.to(device)

    dummy = torch.zeros(1, 3, 128, 128, device=device)
    with torch.no_grad():
        n_tokens = vqvae_quantize(vqvae, dummy).shape[1]
    grid_h = grid_w = int(n_tokens**0.5)
    if grid_h * grid_w != n_tokens:
        raise ValueError(f"token count {n_tokens} is not a square grid")
    print(f"vq tokens={n_tokens} ({grid_h}x{grid_w})", flush=True)

    model, _ = load_lm(model_yaml, ckpt_path, device)

    do_recon = MODE in ("recon", "both")
    do_sample = MODE in ("sample", "both")

    if do_recon:
        print(f"loading {NUM} test images from {data_dir}", flush=True)
        images = load_test_images(data_dir, NUM, device)
        with torch.no_grad():
            gt_codes = vqvae_quantize(vqvae, images)
            vq_imgs = decode_codes(vqvae, gt_codes, grid_h, grid_w)
            input_ids, _, mask = encode_images_to_lm_batch(vqvae, images, bos_id, bos_id)
            logits = model(input_ids, mask)
            tf_codes = logits[:, :-1, :num_codes].argmax(dim=-1)
            tf_imgs = decode_codes(vqvae, tf_codes, grid_h, grid_w)
            eos_pred = logits[:, -1, :].argmax(dim=-1)
            tf_acc = (tf_codes == gt_codes).float().mean().item()
            eos_acc = (eos_pred == bos_id).float().mean().item()
            print(f"teacher-force token acc={tf_acc:.4f}  eos-as-last={eos_acc:.4f}", flush=True)
        recon_rows = []
        for i in range(images.size(0)):
            row = pad_stack(
                [to_uint8(images[i]), to_uint8(vq_imgs[i]), to_uint8(tf_imgs[i])],
                axis=1,
            )
            recon_rows.append(row)
            save_rgb(out_dir / f"recon_{i:02d}.png", row)
        save_rgb(out_dir / "recon_grid.png", pad_stack(recon_rows, axis=0))

    if do_sample:
        sample_codes = generate_codes(
            model,
            bos_id=bos_id,
            num_codes=num_codes,
            num_tokens=n_tokens,
            batch_size=NUM,
            device=device,
            temperature=TEMPERATURE,
            top_k=TOP_K,
        )
        with torch.no_grad():
            sample_imgs = decode_codes(vqvae, sample_codes, grid_h, grid_w)
        sample_row = []
        for i in range(sample_imgs.size(0)):
            samp = to_uint8(sample_imgs[i])
            sample_row.append(samp)
            save_rgb(out_dir / f"sample_{i:02d}.png", samp)
        save_rgb(out_dir / "sample_grid.png", pad_stack(sample_row, axis=1))

    print(f"saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
