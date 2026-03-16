"""
检测 text_embedding 是否按预期只训练了 12000 之后的词表（前 12000 行冻结、后半段更新）。

预期：
  - 前 12000 行（frozen）：base 与 fine-tuned 完全一致
  - 后 12000 行（trained）：base 与 fine-tuned 有差异

用法:
  python check_embedding_freeze.py [base.pth] [finetuned.pth] [--freeze-up-to 12000]
"""
import torch
import os
import sys
import argparse


def get_state_dict_from_checkpoint(path, map_location="cpu"):
    """从 checkpoint 取出 state_dict，并统一去掉 module. 前缀。"""
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            raw = ckpt["model"]
        elif "model_state_dict" in ckpt:
            raw = ckpt["model_state_dict"]
        else:
            raw = ckpt
    else:
        raw = ckpt
    out = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        key = k
        while key.startswith("module."):
            key = key[7:]
        out[key] = v
    return out


def check_text_embedding_freeze(base_path, ft_path, freeze_up_to=12000):
    """
    检查 text_embedding.weight 是否只有 [freeze_up_to:] 被训练。

    Returns:
        dict: {
            "ok": bool,           # 整体是否符合预期
            "frozen_identical": bool,
            "frozen_max_diff": float,
            "trained_has_diff": bool,
            "trained_max_diff": float,
            "vocab_size": int,
            "embed_dim": int,
        }
    """
    sd_base = get_state_dict_from_checkpoint(base_path)
    sd_ft = get_state_dict_from_checkpoint(ft_path)

    key = "text_embedding.weight"
    if key not in sd_base or key not in sd_ft:
        return {
            "ok": False,
            "error": f"Missing '{key}' in one or both checkpoints",
            "frozen_identical": False,
            "frozen_max_diff": None,
            "trained_has_diff": False,
            "trained_max_diff": None,
            "vocab_size": None,
            "embed_dim": None,
        }

    w_base = sd_base[key]
    w_ft = sd_ft[key]

    if w_base.shape != w_ft.shape:
        return {
            "ok": False,
            "error": f"Shape mismatch: base {w_base.shape} vs ft {w_ft.shape}",
            "frozen_identical": False,
            "frozen_max_diff": None,
            "trained_has_diff": False,
            "trained_max_diff": None,
            "vocab_size": int(w_base.shape[0]),
            "embed_dim": int(w_base.shape[1]),
        }

    vocab_size, embed_dim = w_base.shape[0], w_base.shape[1]
    if freeze_up_to >= vocab_size:
        return {
            "ok": False,
            "error": f"freeze_up_to={freeze_up_to} >= vocab_size={vocab_size}",
            "frozen_identical": False,
            "frozen_max_diff": None,
            "trained_has_diff": False,
            "trained_max_diff": None,
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
        }

    # 前 freeze_up_to 行：应完全一致（冻结）
    frozen_base = w_base[:freeze_up_to]
    frozen_ft = w_ft[:freeze_up_to]
    frozen_identical = torch.equal(frozen_base, frozen_ft)
    frozen_max_diff = (frozen_base.float() - frozen_ft.float()).abs().max().item()

    # 后 freeze_up_to 行：应有差异（被训练）
    trained_base = w_base[freeze_up_to:]
    trained_ft = w_ft[freeze_up_to:]
    trained_max_diff = (trained_base.float() - trained_ft.float()).abs().max().item()
    trained_has_diff = not torch.equal(trained_base, trained_ft)

    ok = frozen_identical and trained_has_diff

    return {
        "ok": ok,
        "frozen_identical": frozen_identical,
        "frozen_max_diff": frozen_max_diff,
        "trained_has_diff": trained_has_diff,
        "trained_max_diff": trained_max_diff,
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
    }


def main():
    parser = argparse.ArgumentParser(description="Check text_embedding freeze (only rows after freeze_up_to trained)")
    parser.add_argument("base", nargs="?", default="checkpoints/gpt_hoho.pth", help="Base checkpoint path")
    parser.add_argument("finetuned", nargs="?", default="outputs/checkpoints_hohov2_0210/gpt_freeze_yue_epoch_100.pth", help="Fine-tuned checkpoint path")
    parser.add_argument("--freeze-up-to", type=int, default=12000, help="Rows 0:freeze_up_to should be frozen (default: 12000)")
    args = parser.parse_args()

    if not os.path.isfile(args.base):
        print(f"Base checkpoint not found: {args.base}")
        sys.exit(1)
    if not os.path.isfile(args.finetuned):
        print(f"Fine-tuned checkpoint not found: {args.finetuned}")
        sys.exit(1)

    print("Loading checkpoints ...")
    result = check_text_embedding_freeze(args.base, args.finetuned, freeze_up_to=args.freeze_up_to)

    if "error" in result:
        print(f"Error: {result['error']}")
        sys.exit(1)

    freeze_up_to = args.freeze_up_to
    print()
    print("text_embedding.weight 检测结果")
    print("=" * 56)
    print(f"  词表大小: {result['vocab_size']}, embed_dim: {result['embed_dim']}")
    print(f"  冻结区间: [0:{freeze_up_to})  应与 base 完全一致")
    print(f"  训练区间: [{freeze_up_to}:{result['vocab_size']})  应与 base 有差异")
    print()
    print(f"  冻结部分 [0:{freeze_up_to}):")
    print(f"    与 base 完全一致: {result['frozen_identical']}  (max_diff = {result['frozen_max_diff']:.2e})")
    print(f"  训练部分 [{freeze_up_to}:]:")
    print(f"    与 base 有差异:   {result['trained_has_diff']}  (max_diff = {result['trained_max_diff']:.2e})")
    print()
    if result["ok"]:
        print(f"  结论: 符合预期 —— 仅 {freeze_up_to} 之后的词表被训练。")
        sys.exit(0)
    else:
        print("  结论: 不符合预期。")
        if not result["frozen_identical"]:
            print(f"        - 冻结部分与 base 不一致 (max_diff={result['frozen_max_diff']:.2e})，可能被误更新。")
        if not result["trained_has_diff"]:
            print("        - 训练部分与 base 完全一致，可能未参与训练（例如未 zero 梯度或未加入 optimizer）。")
        sys.exit(1)


if __name__ == "__main__":
    main()
