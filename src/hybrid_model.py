"""沿用 AGTTS 的输入、双 head 和生成流程，只替换混合主干。"""
from dataclasses import dataclass

import torch.nn as nn
from torch.nn.functional import scaled_dot_product_attention
from omegaconf import OmegaConf

from .base_model import AGTTSConfig, AGTTSModel, ROOT, load_config
from .ho_model.layers.transformer import LinearTransformer, TraditionalTransformer


@dataclass
class HybridTTSConfig(AGTTSConfig):
    sparse: int = 2  # 每 sparse 层放一层 FA；默认 GDN、FA 交替。


class HybridTTSModel(AGTTSModel):
    def __init__(self, config_path=ROOT / "src/agtts_config.yaml", config=None, sparse=None):
        cfg = config if config is not None else load_config(config_path, HybridTTSConfig)
        # 也接受现有 AGTTSConfig，补齐混合模型配置字段。
        cfg = config_from_dict(OmegaConf.to_container(OmegaConf.structured(cfg)))
        if sparse is not None:
            cfg.sparse = sparse
        if isinstance(cfg.sparse, bool) or not isinstance(cfg.sparse, int) or cfg.sparse < 1:
            raise ValueError("sparse 必须为正整数")
        super().__init__(config=cfg)
        self.sparse = cfg.sparse
        self.blocks = nn.ModuleList(
            TraditionalTransformer(cfg.transformer_config) if (i + 1) % cfg.sparse == 0
            else LinearTransformer(cfg.transformer_config)
            for i in range(cfg.num_layers)
        )
        # 仅切换 FA 算子，参数和 checkpoint 结构保持一致。
        for block in self.blocks:
            if isinstance(block, TraditionalTransformer):
                block.attention.attn_func = scaled_dot_product_attention
        # 继承 model_forward：FA 使用 RoPE/因果 mask，GDN 自身按因果递推。
        # 当前 generate 重算整个前缀，每次 GDN forward 会重置状态，避免跨句串音。


def config_from_dict(data):
    data = dict(data)
    data.pop("dropout", None)
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(HybridTTSConfig), data))
