# TTS v2

直接使用 qt 的 TraditionalTransformer（pre-norm / attention / SwiGLU），保留统一 embedding。
冻结 WavTokenizer 与 CAMPPlus；训练 speaker projection、embedding、AR、final norm 和 text/audio 两个 head。

输入为 `speaker / TEXT_BOS / text / TEXT_EOS / AUDIO_BOS / audio / AUDIO_EOS`。
speaker 是连续 192 维向量，L2 normalize 后投影至模型维度，不经过查表。
全序列使用 causal mask，不能在 text loss 开启时将文本改成双向可见。
loss 为 `audio_CE + 0.01 * text_CE`；标签在 make_batch 内已右移，不要再次 shift。
音频 head 只预测 4096 个 codec codes 与 EOS，不输出 BOS/PAD。

## 环境和迁移

从项目根目录执行命令。当前服务器使用 `/home/lastbasket/miniconda3/envs/ho/bin/python`，运行前可执行 `conda activate ho`。
新增依赖安装在 `.deps`，未修改共享 Python 环境；新服务器可以直接安装 requirements_tts.txt。
另外需要匹配的 torch/torchaudio、WavTokenizer 的依赖，以及相邻的 `../qt/src`。
保留软链 `src_qt -> ../qt/src`（也可将 qt 的 src 复制到 src_qt）。代码不再硬编码 ren7 的绝对路径。

需要迁移：`src/`、`config/`、`train.sh`、`WavTokenizer/`、`src_qt` 所指代码、两个 ckpt 目录、原始数据清单和训练结果。
WavTokenizer checkpoint/config 放在 `ckpt_codec/`；CAMPPlus 放在 `ckpt_speaker/campplus.onnx`。
CAMPPlus 来源：FunAudioLLM/CosyVoice-300M，revision 24c4050。预处理沿用官方 16kHz fbank80 + 均值归一化。
codec 输入使用 24kHz；不做音量峰值归一化，也不切掉一段音频却保留完整文字。

## 极小数据和原始文件清单

WenetSpeech4TTS 需要当前 HF 账号有访问权限。流式提取成对样本，默认最多下载 128MiB，绝不下载完整包：

```bash
python src/download_tiny.py --count 16 --output data/wenet_tiny
python src/prepare_data.py --manifest data/wenet_tiny/manifest.jsonl \
  --output data/tiny.jsonl --val-percent 20
```

归档中 wav/txt 的顺序决定能否在字节上限内配齐；失败会明确报告，不能保证任意小上限都可获取。
无权限时可以先用已有标贝验证代码：

```bash
python src/prepare_data.py --bznsyp BZNSYP --limit 24 --val-percent 20 \
  --output data/smoke_bznsyp.jsonl
```

正式 WenetSpeech4TTS 解压后可直接使用官方 filelist：

```bash
python src/prepare_data.py --root /data/WenetSpeech4TTS \
  --wenet-list /data/WenetSpeech4TTS/Filelists/Standard.lst \
  --output data/standard.jsonl
```

自定义 JSONL 每行为 `{"id":"utt1","text":"你好。","audio":"wavs/utt1.wav"}`。
audio/reference 相对于 JSONL 目录；可选 reference 用于同音色不同句参考。
可选 group 用于按可靠来源/说话人分组划分验证集，默认按 utterance id 哈希划分，不能当作未见说话人验证。
无分组信息时可从目标录音提取 speaker embedding，不编造 speaker ID。

prepare_data.py 只整理 JSONL 清单、划分 train/val 并检查文本和音频头，不提取特征。
Dataset 沿用在线方式：每次取样读取原始录音，执行 WavTokenizer 和 CAMPPlus；不使用数据库或特征缓存。
train/val 共用冻结的前端实例；每个训练进程使用自己的设备。必须 num_workers=0，避免 worker 调用 CUDA。
超长整句、未知文本单元和无效音频记录到 `.rejected.jsonl`，提取后应检查拒绝数量与原因。
完整词表来自 pypinyin 字典并随缓存/checkpoint 保存，不再局限于标贝出现过的拼音。
数字规范化使用 cn2an，标点保留；英文暂按字母建模，不等同于英文词级发音；多音字仍需抽检。

## 训练、续训、推理

```bash
python src/test_tts.py
# 极小数据只跑 3 个 optimizer steps，验证全尺寸双卡训练流程
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node=2 \
  src/train_tts.py --config config/smoke.yaml
# 正式训练先修改 data_manifest/log_dir，保持新实验独立
bash train.sh --config config/train.yaml
# 续训（恢复 optimizer、scheduler、随机状态和进度）
bash train.sh --config config/train.yaml --resume logs/tts_v2/checkpoint-last/training_state
python src/infer.py --ckpt logs/tts_v2/checkpoint-last/model.pth \
  --reference /data/reference.wav --text '今天的天气很好。' --out logs/result.wav
```

有效 batch = 每卡 batch_size × 卡数 × accum_steps。LR scheduler 每次 optimizer 更新只推进一次。
定期记录 text/audio loss、验证 CE 和固定留出句子的自由生成 tokens（val_generated.pt）。
可使用 infer.py 做完整波形试听；greedy 使用 `--temperature 0`，默认是 top-k/top-p 采样。
到长度上限会明确打印 EOS=False；不将截断当作正常结束。
最后一个 checkpoint 目录包含推理权重、模型配置、词表、前处理权重哈希及完整续训状态。
旧单 head checkpoint 不兼容，旧代码在 backup_v1_* 内，旧 logs 不覆盖。

结构和 smoke 测试只证明代码可执行，不证明小样本已训练成可懂语音。

## 新服务器迁移验证

工作目录：`/mnt/data1/ho/tts`，环境：`conda activate ho`。

原 ae 的 25 个 Conda 包、135 个 pip 包版本已核对一致；已补齐前端及用户目录依赖。
WavTokenizer 与 CAMPPlus 权重校验一致，6 项结构测试、完整模型 GPU 训练、真实音频训练及续训到 step 3、正式推理入口均通过。
仅保留 4 条迁移测试样本和少量 WAV/日志；测试产生的随机模型 checkpoint 已清理。正式训练前替换数据清单。

```bash
cd /mnt/data1/ho/tts
conda activate ho
bash train.sh --config config/smoke.yaml
```

本次仅验证运行流程，没有验证训练后的语音质量。

## 本地 WenetSpeech4TTS

`config/train.yaml` 保留用户配置；`config/train_4090.yaml` 使用 batch 4 / accum 32（有效 batch 128），最大长度 2048 实测峰值约 15.9 GiB。
数据入口可直接传 `~/data/TTS/WenetSpeech4TTS`，读取所选 Premium、Basic 的分片清单，不依赖原 tar.gz 是否还存在。

```bash
python src/prepare_wenet.py --root ~/data/TTS/WenetSpeech4TTS --workers 8 --delete-archives
```

每包完整读取并校验 gzip CRC、发布方 MD5、FLAC 采样值及音频/标注数量后，才删除原包。
被过滤的样本仍保留音频和 `txts/` 原始标注。保留各子集的 `*_md5check.txt`，它们用于发现完整分片列表。
完成分片可复用；未完成或校验失败的压缩包保留。最终合并清单位于 `data/wenet_basic_premium.jsonl`。


## 离线特征训练

先在项目目录运行（可重复执行，已完成的分片会跳过）：

```bash
python src/cache_features.py --root ~/data/TTS/WenetSpeech4TTS --output ~/data/TTS/WenetSpeech4TTS/features_sentence_batch_v1 --workers 8 --batch-size 16
python src/train_tts.py --config config/train_cached.yaml
```

提取完成后才生成 `cache.json`；训练前等待日志达到全部样本数。`--limit 512 --shard-size 64` 可用于新的小批测试目录。更改前处理参数时使用新输出目录。

只在句号、问号、感叹号等完整句边界切分，较长侧为训练目标，另一侧为音色参考；两侧均至少 2 秒。少于 6 秒、缺少可用句末边界或字级对齐无法确认的录音保留整段，`cut.mode` 会标记原因，这些样本的参考和目标会重合。

每个分片用 `index.jsonl` 保存样本对应的原始相对路径、目标文字、训练/验证归属和切片秒数；`audio.bin` 保存无损 12-bit audio tokens，`speaker.bin` 保存 FP16 192 维向量，`text.bin` 保存 uint16 文本 tokens。不生成音频切片，不使用 SQLite。分片原子提交，未完成的临时分片在下次运行时重做。

迁移训练数据只需复制整个 `features_sentence_batch_v1` 目录，再修改 `config/train_cached.yaml` 的 `data_manifest`。缓存训练不读取原音频，也不加载文本 tokenizer、WavTokenizer 或 CAMPPlus；推理仍需原来的 codec 和 speaker 权重。缓存与原始录音分组保持相同训练/验证划分。

提取时 CPU 线程并行读取、切分和计算 speaker embedding；GPU 按时长排序后 batch 编码。WavTokenizer 每层按真实长度做反射 padding，关闭 TF32，避免补零改变短音频尾部。`--workers` 是 CPU 线程数，`--batch-size` 是 GPU batch；实测 batch 16 比 32 更快且更省显存。


## 标贝单人对照

数据根目录为 `/mnt/nas/servers2/ho/TTS/BZNSYP`。`src/bznsyp_dataset.py` 的 `BZNSYPDataset` 返回与现有 Dataset 相同的六个字段；训练入口使用 `dataset_mode: bznsyp`。

```bash
python -m src.bznsyp_dataset --root /mnt/nas/servers2/ho/TTS/BZNSYP --device cuda:2
python -m accelerate.commands.launch --config_file config/two_gpu.yaml src/train_tts.py --config config/train_bznsyp.yaml
```

准备阶段去掉文本中的 `#1` 至 `#4` 韵律标记，继续使用当前拼音 tokenizer，保留完整录音。每条音频的 token 和 speaker embedding 各算一次，保存到 `features/features.npz`、`index.jsonl` 和 `cache.json`。audio tokens 为无损 12-bit 打包，speaker embedding 为 FP16；Dataset 启动时把这个小缓存读入内存，取样时不再读音频或运行 encoder。

训练目标与参考录音严格不同：每次 `__getitem__` 从训练集随机选另一条的 embedding；验证参考固定取自训练集，避免使用留出录音或让验证条件随机变化。每条缓存里存自身特征，训练时跨条配对，不固定配对表。

`config/train_bznsyp.yaml` 是从零训练的独立对照：沿用当前 AR、codec、文本前端和有效 batch 128，输出到 `logs/tts_bznsyp`。不要把 Wenet checkpoint 当作该实验的续训入口。
