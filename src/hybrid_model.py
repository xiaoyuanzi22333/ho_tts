"""沿用 AGTTS 的输入、双 head 和生成流程，主干接到 src_qt 的 DeltaQwen。"""
from dataclasses import dataclass

from torch.nn.functional import scaled_dot_product_attention
from omegaconf import OmegaConf

from .base_model import AGTTSConfig, ROOT, TTSAPI, load_config
from .ho_model.layers.transformer import TraditionalTransformer
from .ho_model.model.delta_qwen import DeltaQwen


@dataclass
class HybridTTSConfig(AGTTSConfig):
    sparse: int = 2  # 每 sparse 层放一层 FA；默认 GDN、FA 交替。


class HybridTTSModel(TTSAPI, DeltaQwen):
    def __init__(self, config_path=ROOT / "src/agtts_config.yaml", config=None, sparse=None):
        cfg = config if config is not None else load_config(config_path, HybridTTSConfig)
        # 也接受现有 AGTTSConfig，补齐混合模型配置字段。
        cfg = config_from_dict(OmegaConf.to_container(OmegaConf.structured(cfg)))
        if sparse is not None:
            cfg.sparse = sparse
        if isinstance(cfg.sparse, bool) or not isinstance(cfg.sparse, int) or cfg.sparse < 1:
            raise ValueError("sparse 必须为正整数")
        DeltaQwen.__init__(self, config=cfg, sparse=cfg.sparse, build_lm=False)
        self._init_tts(cfg)
        # 仅切换 FA 算子，参数和 checkpoint 结构保持一致。
        for block in self.blocks:
            if isinstance(block, TraditionalTransformer):
                block.attention.attn_func = scaled_dot_product_attention
        # FA 使用 RoPE/因果 mask，GDN 自身按因果递推。
        # 当前 generate 重算整个前缀，每次 GDN forward 会重置状态，避免跨句串音。


def config_from_dict(data):
    data = dict(data)
    data.pop("dropout", None)
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(HybridTTSConfig), data))
