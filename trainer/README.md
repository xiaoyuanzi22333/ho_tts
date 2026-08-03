# HOTTS Training Guide

[中文版](README_zh.md)

This document covers the training workflow under `trainer/`. Run all commands from the **repository root** unless noted otherwise.

## Overview

Training updates only the GPT backbone (`UnifiedVoice`). The DVAE converts mel spectrograms into discrete codes and is frozen; BigVGAN is not trained here.

```
checkpoints/bpe.model + gpt.pth + config.yaml
            │
            ▼
   ① expand_vocab   → extend SentencePiece (bpe_*.model)
            │
            ▼
   ② expand_gpt     → extend text_embedding / text_head (gpt_*.pth + config_*.yaml)
            │
            ▼
   ③ train / finetune → encode mel with DVAE, train GPT
```

Loss: `loss = 0.1 * loss_text + 0.9 * loss_mel`.

Typical path (expand vocab, then train):

```bash
python trainer/expand_vocab.py
python trainer/expand_gpt.py          # or: python expand_gpt.py at repo root
bash trainer/single_accelerate_script.sh
```

> `expand_vocab` / `expand_gpt` have no CLI yet; the default language is hardcoded. Before switching languages, edit the source and keep **new token count = `added_num_tokens` = `number_text_tokens` delta in config**.

---

## 1. Prepare the base model

```bash
# Environment setup: see the root README
sh model_download.sh
ls checkpoints/bpe.model checkpoints/gpt.pth checkpoints/config.yaml checkpoints/dvae.pth
```

| File | Role |
|------|------|
| `checkpoints/bpe.model` | Base tokenizer |
| `checkpoints/gpt.pth` | Base GPT |
| `checkpoints/config.yaml` | Base architecture (`number_text_tokens=12000`) |
| `checkpoints/dvae.pth` | mel → codes (frozen during training) |

---

## 2. Expand vocabulary: `expand_vocab.py`

Append special tokens to the base BPE and write a new `bpe_*.model`.

```bash
python trainer/expand_vocab.py
```

Current `__main__` defaults to Malay:

- Input: `checkpoints/bpe.model`
- Output: `checkpoints/bpe_malay.model`
- Tokens: `malaya_symbols` (33 `MA_*` symbols)

Other languages are already prepared in the script; switch by editing `__main__`:

| Language | Token source | Suggested output |
|----------|--------------|------------------|
| Malay | `malaya_symbols` (33) | `bpe_malay.model` |
| Japanese | `JP` + `ja_symbols` | `bpe_ja.model` |
| Cantonese | `yue_symbols` (~379) | `bpe_seperate.model` |
| HOHO | `hoho_tokens` (10 emotion tags) | `bpe_hoho.model` |

HOHO tokens: `<moan> <sigh> <hum> <scream> <screamn> <treble> <tremble> <sorrow> <cry> <suck>`.

---

## 3. Expand GPT: `expand_gpt.py`

Initialize new embedding rows from the mean/covariance of existing rows, resize `text_embedding` / `text_head` (and bias), and write a new config.

There are two copies with the same logic but **different defaults**:

| Script | `added_num_tokens` | Output weights | Output config | Bound BPE |
|--------|--------------------|----------------|---------------|-----------|
| `trainer/expand_gpt.py` | 33 | `gpt_malay.pth` | `config_malay.yaml` | `bpe_malay.model` |
| `expand_gpt.py` (repo root) | 10 | `gpt_hoho.pth` | `config_hoho.yaml` | `bpe_hoho.model` |

```bash
# Malay (matches current trainer/expand_vocab default)
python trainer/expand_gpt.py

# HOHO
python expand_gpt.py
```

Language ↔ token size:

| config | BPE | `number_text_tokens` | Delta |
|--------|-----|----------------------|-------|
| `config.yaml` | `bpe.model` | 12000 | — |
| `config_malay.yaml` | `bpe_malay.model` | 12033 | +33 |
| `config_hoho.yaml` | `bpe_hoho.model` | 12010 | +10 |
| `config_ja.yaml` | `bpe_ja.model` | 12042 | +42 |
| `config_yue.yaml` | `bpe_seperate.model` | 12379 | +379 |

---

## 4. Start training

### 4.1 Recommended: single-GPU Accelerate (after vocab expansion)

Main entry: `train_script_accelerate.py`, launched by `single_accelerate_script.sh`. The default example is Malay:

```bash
bash trainer/single_accelerate_script.sh
```

Equivalent to:

```bash
accelerate launch --config_file trainer/single_accelerate_config.yaml \
  trainer/train_script_accelerate.py \
  --epochs 600 \
  --scheduler_step 250 \
  --scheduler_gamma 0.5 \
  --batch_size 16 \
  --grad_accumulation_steps 32 \
  --save_epochs 2 \
  --cfg_path checkpoints/config_malay.yaml \
  --dvae_path checkpoints/dvae.pth \
  --gpt_checkpoint checkpoints/gpt_malay.pth \
  --save_checkpoint outputs/checkpoints_Malaya_0420 \
  --log_dir outputs/logs_Malaya_hotts_0420 \
  --enable_logging
```

Behavior notes:

- Freeze perceiver / conditioning encoder; train text/mel embeddings, heads, and the GPT body at a lower LR.
- Dataset is hardcoded in the script (currently `UNAL_Malaysia_dataset`). Switch language by editing the commented blocks and updating `--cfg_path` / `--gpt_checkpoint`.
- Every `save_epochs`, save `{save_checkpoint}/gpt_freeze_yue_epoch_{N}.pth` (`yue` in the filename is historical and unrelated to the actual language).
- Each epoch also writes `checkpoint_last.pth` at the repo root.

HOHO can be trained in a loop:

```bash
bash trainer/repeat_training.sh   # config_hoho.yaml + gpt_hoho.pth
```

### 4.2 Cantonese single-GPU (vocab usually already expanded)

Cantonese typically uses existing `config_yue.yaml` / `bpe_seperate.model`; expand is usually skipped:

```bash
bash trainer/run_training.sh
# → trainer/train_script.py, dataset_name=zoeng
```

### 4.3 Full-parameter finetune (no vocab expansion)

Finetune all GPT parameters on zh / en / yue:

```bash
bash trainer/run_tune.sh
# → trainer/finetune_script.py --language zh
```

Checkpoints are named `gpt_test_epoch_{N}.pth`.

### 4.4 MinNan and similar (base vocab + Accelerate)

No vocab expansion; freeze conditioning; tune embedding / head / GPT:

```bash
bash trainer/single_tune_script.sh
# → trainer/tune_script_accelerate.py, dataset UNAL_MINNAN_dataset
```

### 4.5 Multi-node

| Script | Notes |
|--------|-------|
| `ddp_script_1.sh` / `ddp_script_2.sh` | `torchrun` + `train_script_ddp.py`; master IP hardcoded as `10.233.120.4` |
| `accelerate_config_{1,2}.yaml` | Two-machine Accelerate configs (`machine_rank` 0/1) |

Update the master IP / Accelerate config when moving clusters.

---

## 5. Training entry comparison

| Script | Distributed | Typical use | Frozen | Output name |
|--------|-------------|-------------|--------|-------------|
| `train_script_accelerate.py` | Accelerate | Multilingual training after expand (primary) | conditioning | `gpt_freeze_yue_epoch_*.pth` |
| `train_script.py` | Single GPU | Cantonese | conditioning | same |
| `train_script_ddp.py` | DDP | Cantonese multi-node | conditioning | same |
| `finetune_script.py` | Single GPU | Full-param base finetune | none | `gpt_test_epoch_*.pth` |
| `finetune_script_ddp.py` | DDP | Full-param multi-node | none | same |
| `tune_script_accelerate.py` | Accelerate | MinNan-style tune without expand | conditioning | `gpt_freeze_yue_epoch_*.pth` |

---

## 6. Datasets and language processors

Defined mainly in `dataset.py`. Audio is unified at 24 kHz with mel / conditioning extraction; `collate_fn` handles padding.

| Dataset | Language | BPE | Text processing |
|---------|----------|-----|-----------------|
| `UNAL_Malaysia_dataset` | Malay | `bpe_malay.model` | Epitran → `MA_` prefix |
| `zoeng_hotts_dataset` / `UNAL_yue_dataset*` | Cantonese | `bpe_seperate.model` | `cantonese` g2p → `Y` prefix |
| `UNAL_JP_dataset*` | Japanese | `bpe_ja.model` | `japanese_processor` → `JP` prefix |
| `UNAL_Special_dataset_HOHO*` | Special SFX | `bpe_hoho.model` | tags + Chinese tokenize |
| `UNAL_MINNAN_dataset` | MinNan | `bpe.model` | standard `TextTokenizer` |
| `WeNet_Speech_ZH_dataset` / `UNAL_zh_dataset` | Chinese | depends | standard / Wenet text |
| `Emilia_hotts_dataset` | English | — | English text |

Helpers:

- `cantonese.py` / `yue_vocab.py`: Cantonese g2p and phone set
- `japanese_processor.py` + `ja_userdic/`: Japanese g2p / user dict
- `malaya_symbols.py`: Malay phone set

**Most dataset roots are hardcoded to `/home/jovyan/work/...`. Edit Dataset constructors or source before running on another machine.**

---

## 7. Config fields (training-related)

Training scripts mainly read GPT / VQVAE structure from config; epochs, LR, and batch size come from argparse / shell.

Important fields:

```yaml
dataset.bpe_model          # tokenizer name (some Datasets still hardcode paths)
gpt.number_text_tokens     # must match post-expand size
gpt.number_mel_codes       # 8194
gpt.condition_type         # conformer_perceiver
dvae_checkpoint / gpt_checkpoint
```

---

## 8. Minimal steps by language

### Malay (matches current script defaults)

```bash
python trainer/expand_vocab.py
python trainer/expand_gpt.py
# edit data paths in train_script_accelerate.py
bash trainer/single_accelerate_script.sh
```

### HOHO

```bash
# 1. Edit expand_vocab.py __main__: use hoho_tokens, output bpe_hoho.model
python trainer/expand_vocab.py
python expand_gpt.py
bash trainer/repeat_training.sh
```

### Cantonese

```bash
# Usually already have bpe_seperate.model / config_yue.yaml / gpt_yue.pth
bash trainer/run_training.sh
```

### MinNan (no vocab expansion)

```bash
bash trainer/single_tune_script.sh
```

### Japanese

```bash
# expand_vocab: ja_tokens → bpe_ja.model (+42, align with config_ja)
# expand_gpt: set added_num_tokens=42, output gpt_ja.pth / config_ja.yaml
# train_script_accelerate.py: enable UNAL_JP_dataset*, update cfg / gpt paths, then accelerate launch
```

---

## 9. Caveats

1. **`number_text_tokens`, BPE new-token count, and `expand_gpt`'s `added_num_tokens` must match**, or `load_state_dict(strict=True)` fails.
2. Language switching is mostly done by editing Python source (dataset choice, expand defaults), not pure CLI.
3. DDP / multi-node IPs and data paths are environment-specific hardcodes.
4. `yue` in checkpoint filenames does not indicate the actual language.
5. For inference, use the matching `config_*.yaml`, `bpe_*.model`, and trained `gpt_*.pth`.
