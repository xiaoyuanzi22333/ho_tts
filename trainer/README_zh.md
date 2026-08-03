# HOTTS 训练指南

[English](README.md)

本文档说明 `trainer/` 下的训练流程。所有命令默认在**仓库根目录**执行。

## 总览

训练只更新 GPT（`UnifiedVoice`）。DVAE 仅用于把 mel 编成 discrete codes，不参与反传；BigVGAN 不参与训练。

```
checkpoints/bpe.model + gpt.pth + config.yaml
            │
            ▼
   ① expand_vocab   → 扩展 SentencePiece（bpe_*.model）
            │
            ▼
   ② expand_gpt     → 扩展 text_embedding / text_head（gpt_*.pth + config_*.yaml）
            │
            ▼
   ③ train / finetune → 用 DVAE 编码 mel，训练 GPT
```

损失：`loss = 0.1 * loss_text + 0.9 * loss_mel`。

常见路径是先扩词表再训：

```bash
python trainer/expand_vocab.py
python trainer/expand_gpt.py          # 或根目录 python expand_gpt.py
bash trainer/single_accelerate_script.sh
```

> `expand_vocab` / `expand_gpt` 目前无 CLI，默认语言写死在脚本里。换语言前必须改源码，并保证 **新增 token 数 = `added_num_tokens` = config 里 `number_text_tokens` 增量**。

---

## 1. 准备基座

```bash
# 环境见仓库根 README
sh model_download.sh
ls checkpoints/bpe.model checkpoints/gpt.pth checkpoints/config.yaml checkpoints/dvae.pth
```

| 文件 | 用途 |
|------|------|
| `checkpoints/bpe.model` | 基座分词器 |
| `checkpoints/gpt.pth` | 基座 GPT |
| `checkpoints/config.yaml` | 基座结构配置（`number_text_tokens=12000`） |
| `checkpoints/dvae.pth` | mel → codes（训练时冻结） |

---

## 2. 扩展词表：`expand_vocab.py`

向基座 BPE 追加 special tokens，写出新的 `bpe_*.model`。

```bash
python trainer/expand_vocab.py
```

当前 `__main__` 默认写马来语：

- 输入：`checkpoints/bpe.model`
- 输出：`checkpoints/bpe_malay.model`
- tokens：`malaya_symbols`（33 个 `MA_*`）

脚本内已预留其它语言，改 `__main__` 即可切换：

| 语言 | tokens 来源 | 建议输出 |
|------|-------------|---------|
| 马来 | `malaya_symbols`（33） | `bpe_malay.model` |
| 日语 | `JP` + `ja_symbols` | `bpe_ja.model` |
| 粤语 | `yue_symbols`（约 379） | `bpe_seperate.model` |
| HOHO | `hoho_tokens`（10 个情绪标签） | `bpe_hoho.model` |

HOHO tokens：`<moan> <sigh> <hum> <scream> <screamn> <treble> <tremble> <sorrow> <cry> <suck>`。

---

## 3. 扩展 GPT：`expand_gpt.py`

在旧 embedding 上按均值/协方差采样初始化新增行，同步扩 `text_embedding`、`text_head`（及 bias），并写出新 config。

仓库里有两份脚本，逻辑相同，**默认语言不同**：

| 脚本 | `added_num_tokens` | 输出权重 | 输出 config | 绑定 BPE |
|------|--------------------|----------|-------------|----------|
| `trainer/expand_gpt.py` | 33 | `gpt_malay.pth` | `config_malay.yaml` | `bpe_malay.model` |
| `expand_gpt.py`（根目录） | 10 | `gpt_hoho.pth` | `config_hoho.yaml` | `bpe_hoho.model` |

```bash
# 马来（与当前 trainer/expand_vocab 默认配套）
python trainer/expand_gpt.py

# HOHO
python expand_gpt.py
```

已有语言与 token 规模对照：

| config | BPE | `number_text_tokens` | 增量 |
|--------|-----|----------------------|------|
| `config.yaml` | `bpe.model` | 12000 | — |
| `config_malay.yaml` | `bpe_malay.model` | 12033 | +33 |
| `config_hoho.yaml` | `bpe_hoho.model` | 12010 | +10 |
| `config_ja.yaml` | `bpe_ja.model` | 12042 | +42 |
| `config_yue.yaml` | `bpe_seperate.model` | 12379 | +379 |

---

## 4. 开始训练

### 4.1 推荐：单卡 Accelerate（扩词后训练）

当前主力脚本是 `train_script_accelerate.py`，由 `single_accelerate_script.sh` 启动。默认示例为马来：

```bash
bash trainer/single_accelerate_script.sh
```

等价于：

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

训练行为要点：

- 冻结 `perceiver` / conditioning encoder；训练 text/mel embedding、head，以及较低 LR 的 GPT 主体。
- 数据集在脚本内硬编码（当前为 `UNAL_Malaysia_dataset`）。换语言需改源码里注释块，并同步改 `--cfg_path` / `--gpt_checkpoint`。
- 每 `save_epochs` 保存 `{save_checkpoint}/gpt_freeze_yue_epoch_{N}.pth`（文件名含 `yue` 是历史遗留，与真实语言无关）。
- 每个 epoch 额外写仓库根目录 `checkpoint_last.pth`。

HOHO 可循环训练：

```bash
bash trainer/repeat_training.sh   # config_hoho.yaml + gpt_hoho.pth
```

### 4.2 粤语单卡（通常已有扩好的词表）

粤语常用现成 `config_yue.yaml` / `bpe_seperate.model`，一般无需再 expand：

```bash
bash trainer/run_training.sh
# → trainer/train_script.py，dataset_name=zoeng
```

### 4.3 不扩词的全参微调

对基座 GPT 全参数微调（中/英/粤）：

```bash
bash trainer/run_tune.sh
# → trainer/finetune_script.py --language zh
```

保存名为 `gpt_test_epoch_{N}.pth`。

### 4.4 闽南等（基座词表 + Accelerate）

不扩词，冻结 conditioning，微调 embedding / head / GPT：

```bash
bash trainer/single_tune_script.sh
# → trainer/tune_script_accelerate.py，数据集 UNAL_MINNAN_dataset
```

### 4.5 多机

| 脚本 | 说明 |
|------|------|
| `ddp_script_1.sh` / `ddp_script_2.sh` | `torchrun` + `train_script_ddp.py`，IP 写死为 `10.233.120.4` |
| `accelerate_config_{1,2}.yaml` | 双机 Accelerate 配置（`machine_rank` 0/1） |

换集群时务必改 master IP / accelerate config。

---

## 5. 训练入口对照

| 脚本 | 分布式 | 典型用途 | 冻结 | 输出命名 |
|------|--------|----------|------|----------|
| `train_script_accelerate.py` | Accelerate | 扩词后多语训练（当前主力） | conditioning | `gpt_freeze_yue_epoch_*.pth` |
| `train_script.py` | 单卡 | 粤语 | conditioning | 同上 |
| `train_script_ddp.py` | DDP | 粤语多机 | conditioning | 同上 |
| `finetune_script.py` | 单卡 | 基座全参微调 | 无 | `gpt_test_epoch_*.pth` |
| `finetune_script_ddp.py` | DDP | 全参多机 | 无 | 同上 |
| `tune_script_accelerate.py` | Accelerate | 闽南等不扩词 tune | conditioning | `gpt_freeze_yue_epoch_*.pth` |

---

## 6. 数据集与语言处理

主要定义在 `dataset.py`。音频统一：24 kHz、抽 mel / conditioning，`collate_fn` 做 padding。

| Dataset | 语言 | BPE | 文本处理 |
|---------|------|-----|----------|
| `UNAL_Malaysia_dataset` | 马来 | `bpe_malay.model` | Epitran → `MA_` 前缀 |
| `zoeng_hotts_dataset` / `UNAL_yue_dataset*` | 粤 | `bpe_seperate.model` | `cantonese` g2p → `Y` 前缀 |
| `UNAL_JP_dataset*` | 日 | `bpe_ja.model` | `japanese_processor` → `JP` 前缀 |
| `UNAL_Special_dataset_HOHO*` | 特殊音效 | `bpe_hoho.model` | 标签 + 中文 tokenize |
| `UNAL_MINNAN_dataset` | 闽南 | `bpe.model` | 标准 `TextTokenizer` |
| `WeNet_Speech_ZH_dataset` / `UNAL_zh_dataset` | 中 | 视配置 | 标准 / Wenet 文本 |
| `Emilia_hotts_dataset` | 英 | — | 英文文本 |

辅助模块：

- `cantonese.py` / `yue_vocab.py`：粤语 g2p 与音素表
- `japanese_processor.py` + `ja_userdic/`：日语 g2p / 用户词典
- `malaya_symbols.py`：马来音素表

**数据根路径大量硬编码为 `/home/jovyan/work/...`，换机器前必须改 Dataset 构造参数或源码。**

---

## 7. 配置字段（训练相关）

训练脚本主要读取 config 中的 GPT / VQVAE 结构；epochs、lr、batch 等在 argparse / shell 里。

关键字段：

```yaml
dataset.bpe_model          # 分词器名（部分 Dataset 仍硬编码路径）
gpt.number_text_tokens     # 必须与扩词后一致
gpt.number_mel_codes       # 8194
gpt.condition_type         # conformer_perceiver
dvae_checkpoint / gpt_checkpoint
```

---

## 8. 按语言的最小步骤

### 马来（与当前脚本默认一致）

```bash
python trainer/expand_vocab.py
python trainer/expand_gpt.py
# 修改 train_script_accelerate.py 中数据路径
bash trainer/single_accelerate_script.sh
```

### HOHO

```bash
# 1. 改 expand_vocab.py 的 __main__：用 hoho_tokens，输出 bpe_hoho.model
python trainer/expand_vocab.py
python expand_gpt.py
bash trainer/repeat_training.sh
```

### 粤语

```bash
# 通常已有 bpe_seperate.model / config_yue.yaml / gpt_yue.pth
bash trainer/run_training.sh
```

### 闽南（不扩词）

```bash
bash trainer/single_tune_script.sh
```

### 日语

```bash
# expand_vocab：ja_tokens → bpe_ja.model（+42，与 config_ja 对齐）
# expand_gpt：改 added_num_tokens=42，输出 gpt_ja.pth / config_ja.yaml
# train_script_accelerate.py：启用 UNAL_JP_dataset*，改 cfg / gpt 路径后 accelerate launch
```

---

## 9. 注意事项

1. **`number_text_tokens`、BPE 新增数、`expand_gpt` 的 `added_num_tokens` 三者必须一致**，否则 `load_state_dict(strict=True)` 会失败。
2. 换语言主要靠改 Python 源码（dataset 选择、expand 默认值），不是纯 CLI。
3. DDP / 多机配置里的 IP、数据路径是环境相关硬编码。
4. Checkpoint 文件名里的 `yue` 不代表实际语言。
5. 推理时需使用与训练一致的 `config_*.yaml`、`bpe_*.model` 和训好的 `gpt_*.pth`。
