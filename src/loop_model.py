"""沿用 AGTTS 的输入、双 head 和生成流程，主干接到 src_qt 的 Qwen3_Loop。"""
from dataclasses import dataclass

from omegaconf import OmegaConf

from src.base_model import AGTTSConfig, ROOT, TTSAPI, load_config
try:
    from src.ho_model.model.qwen_loop import Qwen3_Loop
except ImportError:
    from src_qt.ho_model.model.qwen_loop import Qwen3_Loop


@dataclass
class LoopTTSConfig(AGTTSConfig):
    loop_cycle: int = 2
    outer_blocks: int = 2  # 12 层执行深度对应 2 + 4×2 + 2。


class LoopTTSModel(TTSAPI, Qwen3_Loop):
    def __init__(self, config_path=ROOT / "src/loop_config.yaml", config=None):
        cfg = config if config is not None else load_config(config_path, LoopTTSConfig)
        cfg = config_from_dict(OmegaConf.to_container(OmegaConf.structured(cfg)))
        Qwen3_Loop.__init__(
            self,
            config=cfg,
            loop_cycle=cfg.loop_cycle,
            outer_blocks=cfg.outer_blocks,
            build_lm=False,
        )
        self._init_tts(cfg)


def config_from_dict(data):
    data = dict(data)
    data.pop("dropout", None)
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(LoopTTSConfig), data))


if __name__ == "__main__":
    import torch
    model = LoopTTSModel().eval().cuda()
    text_ids = [0]
    speaker_embedding = torch.zeros(model.config.speaker_dim).cuda()
    codes, ended = model.generate(text_ids, speaker_embedding, max_new_tokens=1000, temperature=0)
    print(codes)
    print(ended)
