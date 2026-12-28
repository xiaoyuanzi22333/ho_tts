import argparse
import sys
from pathlib import Path

import torch
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.base_model import AGTTSModel, config_from_dict
from src.codec import AudioCodec, SpeakerEncoder, SPEAKER_CKPT, CODEC_CKPT, CODEC_CONFIG, file_hash
from src.pinyin_vocab import PinyinTokenizer

# int8只能用专门的torchao进行量化
from torchao.quantization import quantize_, Int8WeightOnlyConfig

def select_linear(model, fqn):
    return (
        isinstance(model, torch.nn.Linear)
        and fqn.startswith(("blocks.", "pre_blocks.", "loop_blocks.", "post_blocks."))
    )


def main():
    parser = argparse.ArgumentParser(description="参考音频 + 新文本 -> 语音")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--speaker-model", default=str(SPEAKER_CKPT))
    parser.add_argument("--out", default="logs/infer_v2.wav")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.temperature < 0 or not 0 < args.top_p <= 1 or args.max_new_tokens < 1:
        raise ValueError("temperature >= 0，0 < top-p <= 1，max-new-tokens > 0")
    torch.manual_seed(args.seed)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if state.get("version") != 2:
        raise ValueError("需要新版双 head checkpoint，旧 checkpoint 不能直接加载")
    expected = state["preprocessing"]
    for name, path in [("codec_sha256", CODEC_CKPT), ("codec_config_sha256", CODEC_CONFIG),
                       ("speaker_sha256", args.speaker_model)]:
        if file_hash(path) != expected[name]:
            raise ValueError(f"{name} 与训练时不一致")
    tokenizer = PinyinTokenizer.from_state_dict(state["tokenizer"])
    text_ids = [tokenizer.bos] + tokenizer.encode(args.text) + [tokenizer.eos]
    model_cls, parse_config = AGTTSModel, config_from_dict
    # loop / 混合 checkpoint 分别保存 loop_cycle、sparse，按配置恢复同一主干。
    if "loop_cycle" in state["config"]:
        from src.loop_model import LoopTTSModel, config_from_dict as loop_config
        model_cls, parse_config = LoopTTSModel, loop_config
    elif "sparse" in state["config"]:
        from src.hybrid_model import HybridTTSModel, config_from_dict as hybrid_config
        model_cls, parse_config = HybridTTSModel, hybrid_config
    model = model_cls(config=parse_config(state["config"])).to(args.device).eval()
    model.load_state_dict(state["model"])
    speaker = SpeakerEncoder(args.speaker_model).encode(args.reference)
    
    # 这里开始进行量化
    # 把所有的参数都转化为bf16
    model.to(torch.bfloat16)
    # 特定的参数转化为Int8, 其他的保持不变
    quantize_(
        model,
        Int8WeightOnlyConfig(),
        filter_fn = select_linear,
    )
    
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(args.device).startswith("cuda")):
        codes, ended = model.stream_generate(text_ids, speaker, args.max_new_tokens,
                                      args.temperature, args.top_k, args.top_p)
    if not codes:
        raise RuntimeError("第一步就生成 EOS，没有音频；检查训练效果")
    wav = AudioCodec(args.device).decode(codes)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.detach().cpu().T.numpy(), 24000, subtype="PCM_16")
    torch.save({"text": args.text, "codes": codes, "ended": ended}, path.with_suffix(".tokens.pt"))
    print(f"tokens={len(codes)}, duration={wav.size(-1)/24000:.2f}s, EOS={ended}, saved={path}")
    if not ended:
        print("注意：到达长度上限，并非模型主动结束。")


if __name__ == "__main__":
    main()