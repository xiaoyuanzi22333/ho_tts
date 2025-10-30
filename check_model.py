#!/usr/bin/env python3
"""
检查模型权重的数值稳定性
"""

import torch
import os
from omegaconf import OmegaConf
from indextts.gpt.model import UnifiedVoice
from indextts.utils.checkpoint import load_checkpoint


def check_model_stability(model_path, config_path="checkpoints/config_yue.yaml"):
    """
    检查模型权重的数值稳定性
    
    Args:
        model_path: 模型权重文件路径
        config_path: 配置文件路径
    """
    print(f"🔍 检查模型稳定性: {model_path}")
    
    # 加载配置
    cfg = OmegaConf.load(config_path)
    
    # 创建模型
    model = UnifiedVoice(**cfg.gpt)
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # 检查权重
    print("\n📊 权重统计:")
    total_params = 0
    inf_count = 0
    nan_count = 0
    zero_count = 0
    large_count = 0
    
    for name, param in state_dict.items():
        total_params += param.numel()
        
        # 检查无穷大
        if torch.isinf(param).any():
            inf_count += torch.isinf(param).sum().item()
            print(f"⚠️  {name}: 包含无穷大值")
        
        # 检查NaN
        if torch.isnan(param).any():
            nan_count += torch.isnan(param).sum().item()
            print(f"⚠️  {name}: 包含NaN值")
        
        # 检查零值
        zero_count += (param == 0).sum().item()
        
        # 检查大值
        large_count += (torch.abs(param) > 10).sum().item()
        
        # 检查数值范围
        param_min = param.min().item()
        param_max = param.max().item()
        if abs(param_min) > 10 or abs(param_max) > 10:
            print(f"📈 {name}: 范围 [{param_min:.4f}, {param_max:.4f}]")
    
    print(f"\n📋 统计摘要:")
    print(f"   总参数数: {total_params:,}")
    print(f"   无穷大值: {inf_count:,} ({inf_count/total_params*100:.4f}%)")
    print(f"   NaN值: {nan_count:,} ({nan_count/total_params*100:.4f}%)")
    print(f"   零值: {zero_count:,} ({zero_count/total_params*100:.4f}%)")
    print(f"   大值(>10): {large_count:,} ({large_count/total_params*100:.4f}%)")
    
    # 加载到模型
    try:
        model.load_state_dict(state_dict, strict=True)
        print("✅ 模型权重加载成功")
    except Exception as e:
        print(f"❌ 模型权重加载失败: {e}")
        return False
    
    # 检查模型参数
    print("\n🔧 模型参数检查:")
    model.eval()
    
    for name, param in model.named_parameters():
        if torch.isinf(param).any():
            print(f"⚠️  模型参数 {name}: 包含无穷大值")
        if torch.isnan(param).any():
            print(f"⚠️  模型参数 {name}: 包含NaN值")
    
    return inf_count == 0 and nan_count == 0


def fix_model_weights(model_path, output_path=None):
    """
    修复模型权重中的数值问题
    
    Args:
        model_path: 原始模型路径
        output_path: 修复后的模型保存路径
    """
    print(f"🔧 修复模型权重: {model_path}")
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # 修复权重
    fixed_count = 0
    for name, param in state_dict.items():
        # 替换无穷大值
        if torch.isinf(param).any():
            inf_mask = torch.isinf(param)
            state_dict[name][inf_mask] = 0.0
            fixed_count += inf_mask.sum().item()
            print(f"🔧 修复 {name}: 替换 {inf_mask.sum().item()} 个无穷大值")
        
        # 替换NaN值
        if torch.isnan(param).any():
            nan_mask = torch.isnan(param)
            state_dict[name][nan_mask] = 0.0
            fixed_count += nan_mask.sum().item()
            print(f"🔧 修复 {name}: 替换 {nan_mask.sum().item()} 个NaN值")
        
        # 裁剪大值
        large_mask = torch.abs(param) > 10
        if large_mask.any():
            state_dict[name][large_mask] = torch.sign(param[large_mask]) * 10
            fixed_count += large_mask.sum().item()
            print(f"🔧 修复 {name}: 裁剪 {large_mask.sum().item()} 个大值")
    
    print(f"✅ 总共修复了 {fixed_count} 个数值问题")
    
    # 保存修复后的模型
    if output_path is None:
        base_name = os.path.splitext(model_path)[0]
        output_path = f"{base_name}_fixed.pth"
    
    torch.save({'model': state_dict}, output_path)
    print(f"💾 修复后的模型保存到: {output_path}")
    
    return output_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description="检查模型稳定性")
    parser.add_argument("--model_path", help="模型权重文件路径")
    parser.add_argument("--fix", action="store_true", help="修复数值问题")
    parser.add_argument("--output", help="修复后的模型保存路径")
    
    args = parser.parse_args()
    
    # 检查模型稳定性
    is_stable = check_model_stability(args.model_path)
    
    if not is_stable and args.fix:
        print("\n🔧 开始修复模型权重...")
        fixed_path = fix_model_weights(args.model_path, args.output)
        
        print("\n🔍 重新检查修复后的模型...")
        check_model_stability(fixed_path)
    
    if is_stable:
        print("\n✅ 模型权重数值稳定")
    else:
        print("\n❌ 模型权重存在数值问题")


if __name__ == "__main__":
    main()