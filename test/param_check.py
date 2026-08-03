"""
Compare two GPT checkpoints: which structures have identical params vs fine-tuned (different).
Usage: python param_check.py [base.pth] [finetuned.pth]
Default: checkpoints/gpt_hoho.pth vs outputs/checkpoints_hohov2_0209/gpt_freeze_yue_epoch_100.pth
"""
import torch
import os
import sys
from collections import defaultdict


def get_state_dict_from_checkpoint(path, map_location="cpu"):
    """Load checkpoint and return a normalized state_dict (strip 'module.' prefix)."""
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            raw = ckpt["model"]
        elif "model_state_dict" in ckpt:
            raw = ckpt["model_state_dict"]
        else:
            # assume whole thing is state_dict
            raw = ckpt
    else:
        raw = ckpt

    # normalize keys: remove 'module.' prefix
    out = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        key = k
        while key.startswith("module."):
            key = key[7:]
        out[key] = v
    return out


def get_structure(key):
    """Return top-level module name. e.g. 'gpt.transformer.h.0.attn.weight' -> 'gpt'."""
    return key.split(".")[0]


def compare_state_dicts(sd_base, sd_ft):
    """Compare two state dicts. Return (same_keys, only_base, only_ft, diff_by_structure)."""
    keys_base = set(sd_base.keys())
    keys_ft = set(sd_ft.keys())
    common = keys_base & keys_ft
    only_base = keys_base - keys_ft
    only_ft = keys_ft - keys_base

    same_keys = []
    diff_keys = []
    for k in common:
        a, b = sd_base[k], sd_ft[k]
        if a.shape != b.shape:
            diff_keys.append((k, "shape_mismatch", None))
        elif torch.equal(a, b):
            same_keys.append(k)
        else:
            diff_keys.append((k, "values_differ", (a.numel(), (a - b).abs().max().item())))

    # group by structure
    structure_same = defaultdict(list)
    structure_diff = defaultdict(list)
    for k in same_keys:
        structure_same[get_structure(k)].append(k)
    for item in diff_keys:
        k = item[0]
        structure_diff[get_structure(k)].append(item)

    return {
        "same_keys": same_keys,
        "diff_keys": diff_keys,
        "only_base": only_base,
        "only_ft": only_ft,
        "structure_same": dict(structure_same),
        "structure_diff": dict(structure_diff),
    }


def main():
    base_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/gpt_hoho.pth"
    ft_path = sys.argv[2] if len(sys.argv) > 2 else "outputs/checkpoints_hohov2_0210/gpt_freeze_yue_epoch_1.pth"

    if not os.path.isfile(base_path):
        print(f"Base checkpoint not found: {base_path}")
        return
    if not os.path.isfile(ft_path):
        print(f"Fine-tuned checkpoint not found: {ft_path}")
        return

    print("Loading checkpoints ...")
    sd_base = get_state_dict_from_checkpoint(base_path)
    sd_ft = get_state_dict_from_checkpoint(ft_path)

    print(f"Base checkpoint: {len(sd_base)} params")
    print(f"Fine-tuned checkpoint: {len(sd_ft)} params")
    print()

    result = compare_state_dicts(sd_base, sd_ft)

    # Keys only in one checkpoint
    if result["only_base"]:
        print("Keys only in BASE (missing in fine-tuned):")
        for k in sorted(result["only_base"])[:20]:
            print(f"  {k}")
        if len(result["only_base"]) > 20:
            print(f"  ... and {len(result['only_base']) - 20} more")
        print()
    if result["only_ft"]:
        print("Keys only in FINE-TUNED (missing in base):")
        for k in sorted(result["only_ft"])[:20]:
            print(f"  {k}")
        if len(result["only_ft"]) > 20:
            print(f"  ... and {len(result['only_ft']) - 20} more")
        print()

    # All structure names
    all_structures = set(result["structure_same"].keys()) | set(result["structure_diff"].keys())
    all_structures = sorted(all_structures)

    print("=" * 60)
    print("By structure: IDENTICAL (params unchanged, not fine-tuned)")
    print("=" * 60)
    for name in all_structures:
        same_list = result["structure_same"].get(name, [])
        diff_list = result["structure_diff"].get(name, [])
        if diff_list:
            continue
        if same_list:
            print(f"  {name}: {len(same_list)} params identical")
    print()

    print("=" * 60)
    print("By structure: FINE-TUNED (has changed params)")
    print("=" * 60)
    for name in all_structures:
        diff_list = result["structure_diff"].get(name, [])
        same_list = result["structure_same"].get(name, [])
        if not diff_list:
            continue
        total = len(same_list) + len(diff_list)
        print(f"  {name}: {len(diff_list)} params changed, {len(same_list)} unchanged (total {total})")
        for item in diff_list[:5]:
            k, reason, extra = item[0], item[1], item[2]
            if reason == "shape_mismatch":
                print(f"      [shape] {k}")
            else:
                numel, max_diff = extra
                print(f"      [values] {k} (max_diff={max_diff:.6f})")
        if len(diff_list) > 5:
            print(f"      ... and {len(diff_list) - 5} more")
    print()

    # Summary counts
    n_same = len(result["same_keys"])
    n_diff = len(result["diff_keys"])
    print("Summary:")
    print(f"  Params identical (consistent): {n_same}")
    print(f"  Params different (fine-tuned): {n_diff}")
    print(f"  Structures fully identical: {len([s for s in all_structures if s in result['structure_same'] and s not in result['structure_diff']])}")
    print(f"  Structures with any fine-tuned params: {len(result['structure_diff'])}")


if __name__ == "__main__":
    main()
