"""结构验证，不把随机模型生成的音频当成训练成功。"""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.base_model import AGTTSModel, AGTTSConfig
from src.hybrid_model import HybridTTSConfig, HybridTTSModel
from src.loop_model import LoopTTSConfig, LoopTTSModel
from src.pinyin_vocab import PinyinTokenizer
try:
    from src.ho_model.model.delta_qwen import DeltaQwen
    from src.ho_model.model.qwen3_06b import Qwen3_06B
    from src.ho_model.model.qwen_loop import Qwen3_Loop
except ImportError:
    from src_qt.ho_model.model.delta_qwen import DeltaQwen
    from src_qt.ho_model.model.qwen3_06b import Qwen3_06B
    from src_qt.ho_model.model.qwen_loop import Qwen3_Loop


class TTSTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        cfg = AGTTSConfig(vocab_size=40, embedding_dim=32, num_layers=2)
        cfg.pos_config.dim = 8
        cfg.pos_config.max_len = 128
        cfg.transformer_config.input_dim = 32
        cfg.transformer_config.hidden_dim = 64
        cfg.transformer_config.attention_config.in_dim = 32
        cfg.transformer_config.attention_config.head_num = 4
        cfg.transformer_config.attention_config.head_dim = 8
        self.model = AGTTSModel(config=cfg)
        self.text = [torch.tensor([2, 10, 11, 3]), torch.tensor([2, 12, 3])]
        self.audio = [torch.tensor([0, 4095]), torch.tensor([4])]
        self.speaker = torch.randn(2, 192)

    def test_labels_and_padding(self):
        ids, tt, at = self.model.make_batch(self.text, self.audio)
        self.assertEqual(tt[0].tolist(), [-100, 10, 11, 3, -100, -100, -100, -100, -100])
        self.assertEqual(at[0].tolist(), [-100]*5 + [0, 4095, 4096, -100])
        self.assertEqual(at[1].tolist(), [-100]*4 + [4, 4096, -100, -100, -100])
        self.assertTrue((ids[1, -2:] == self.model.pad_id).all())

    def test_future_and_padding_do_not_leak(self):
        m = self.model.eval()
        ids, _, _ = m.make_batch(self.text, self.audio)
        with torch.no_grad():
            a = m.model_forward(ids, self.speaker)
            changed = ids.clone()
            changed[0, 6] = m.audio_offset + 7
            b = m.model_forward(changed, self.speaker)
            torch.testing.assert_close(a[0, :6], b[0, :6])
            single = m.model_forward(ids[1:2, :7], self.speaker[1:2])
            torch.testing.assert_close(a[1, :7], single[0])

    def test_both_heads_and_speaker_receive_gradients(self):
        result = self.model(self.text, self.audio, self.speaker)
        result["loss"].backward()
        for name in ["text_head", "wav_head", "speaker_projection"]:
            grad = getattr(self.model, name).weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        m = self.model.eval()
        ids, _, _ = m.make_batch(self.text, self.audio)
        with torch.no_grad():
            a = m.model_forward(ids, self.speaker)
            b = m.model_forward(ids, self.speaker.flip(0))
        self.assertGreater((a-b).abs().max().item(), 0)

    def test_training_and_inference_prefix_match(self):
        m = self.model.eval()
        ids, _, _ = m.make_batch(self.text[:1], self.audio[:1])
        with torch.no_grad():
            full = m.model_forward(ids, self.speaker[:1])
            prefix = ids[:, :len(self.text[0])+2]
            first = m.model_forward(prefix, self.speaker[:1])[:, -1]
        torch.testing.assert_close(full[:, prefix.size(1)-1], first)
        # 强制 EOS，验证真正停止，不输出 BOS/PAD 给 codec。
        with torch.no_grad():
            m.wav_head.weight.zero_()
            hidden = first[0]
            m.wav_head.weight[m.audio_eos].copy_(hidden)
        codes, ended = m.generate(self.text[0].tolist(), self.speaker[0], temperature=0)
        self.assertEqual(codes, [])
        self.assertTrue(ended)

    def test_tokenizer_roundtrip(self):
        tokenizer = PinyinTokenizer()
        copy = PinyinTokenizer.from_state_dict(tokenizer.state_dict())
        for text in ["今天是2026年11月16日。", "重庆银行有3个人。", "女儿喜欢ABC。"]:
            ids = tokenizer.encode(text)
            self.assertEqual(ids, copy.encode(text))
            self.assertTrue(all(0 <= x < len(tokenizer) for x in ids))
        self.assertIn("。", tokenizer.tokenize("你好。"))
        with self.assertRaises(ValueError):
            tokenizer.encode("你好🙂")

    def test_checkpointing_and_sampling(self):
        self.model.config.num_checkpoints = 2
        result = self.model(self.text, self.audio, self.speaker)
        result["loss"].backward()
        self.assertTrue(torch.isfinite(self.model.blocks[1].attention.q.weight.grad).all())
        self.model.eval()
        codes, ended = self.model.generate(self.text[0].tolist(), self.speaker[0],
                                          max_new_tokens=4, temperature=0.8, top_k=10, top_p=0.8)
        self.assertLessEqual(len(codes), 4)
        self.assertTrue(all(0 <= x < 4096 for x in codes))

    def test_backbone_comes_from_src_qt(self):
        self.assertIsInstance(self.model, Qwen3_06B)
        self.assertFalse(hasattr(self.model, "lm_head"))
        hybrid_cfg = HybridTTSConfig(vocab_size=40, embedding_dim=32, num_layers=2, sparse=2)
        hybrid_cfg.pos_config.dim = 8
        hybrid_cfg.pos_config.max_len = 128
        hybrid_cfg.transformer_config.input_dim = 32
        hybrid_cfg.transformer_config.hidden_dim = 64
        hybrid_cfg.transformer_config.attention_config.in_dim = 32
        hybrid_cfg.transformer_config.attention_config.head_num = 4
        hybrid_cfg.transformer_config.attention_config.head_dim = 8
        hybrid = HybridTTSModel(config=hybrid_cfg)
        self.assertIsInstance(hybrid, DeltaQwen)
        self.assertFalse(hasattr(hybrid, "lm_head"))


class LoopTTSTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        cfg = LoopTTSConfig(vocab_size=40, embedding_dim=32, num_layers=4,
                            loop_cycle=2, outer_blocks=1)
        cfg.pos_config.dim = 8
        cfg.pos_config.max_len = 128
        cfg.transformer_config.input_dim = 32
        cfg.transformer_config.hidden_dim = 64
        cfg.transformer_config.attention_config.in_dim = 32
        cfg.transformer_config.attention_config.head_num = 4
        cfg.transformer_config.attention_config.head_dim = 8
        self.model = LoopTTSModel(config=cfg)
        self.text = [torch.tensor([2, 10, 11, 3]), torch.tensor([2, 12, 3])]
        self.audio = [torch.tensor([0, 4095]), torch.tensor([4])]
        self.speaker = torch.randn(2, 192)

    def test_inherits_qwen_loop_and_shares_core(self):
        self.assertIsInstance(self.model, Qwen3_Loop)
        self.assertFalse(hasattr(self.model, "lm_head"))
        self.assertEqual(len(self.model.pre_blocks), 1)
        self.assertEqual(len(self.model.loop_blocks), 1)
        self.assertEqual(len(self.model.post_blocks), 1)
        unique = (len(self.model.pre_blocks) + len(self.model.loop_blocks)
                  + len(self.model.post_blocks))
        executed = (len(self.model.pre_blocks)
                    + len(self.model.loop_blocks) * self.model.loop_cycle
                    + len(self.model.post_blocks))
        self.assertEqual(unique, 3)
        self.assertEqual(executed, 4)

    def test_invalid_layout_rejected(self):
        cfg = LoopTTSConfig(vocab_size=40, embedding_dim=32, num_layers=5,
                            loop_cycle=2, outer_blocks=1)
        cfg.pos_config.dim = 8
        cfg.transformer_config.input_dim = 32
        cfg.transformer_config.hidden_dim = 64
        cfg.transformer_config.attention_config.in_dim = 32
        cfg.transformer_config.attention_config.head_num = 4
        cfg.transformer_config.attention_config.head_dim = 8
        with self.assertRaises(ValueError):
            LoopTTSModel(config=cfg)

    def test_labels_and_future_do_not_leak(self):
        ids, tt, at = self.model.make_batch(self.text, self.audio)
        self.assertEqual(tt[0].tolist(), [-100, 10, 11, 3, -100, -100, -100, -100, -100])
        self.assertEqual(at[0].tolist(), [-100]*5 + [0, 4095, 4096, -100])
        m = self.model.eval()
        with torch.no_grad():
            a = m.model_forward(ids, self.speaker)
            changed = ids.clone()
            changed[0, 6] = m.audio_offset + 7
            b = m.model_forward(changed, self.speaker)
            torch.testing.assert_close(a[0, :6], b[0, :6])

    def test_cache_matches_full_forward(self):
        m = self.model.eval()
        ids, _, _ = m.make_batch(self.text[:1], self.audio[:1])
        speaker = self.speaker[:1]
        with torch.no_grad():
            full = m.model_forward(ids, speaker)
            prefix = ids[:, :-1]
            m.model_forward(prefix, speaker, use_cache=True)
            step = m.model_forward(ids[:, -1:], speaker, use_cache=True)
        torch.testing.assert_close(full[:, -1], step[:, 0], atol=1e-4, rtol=1e-4)

    def test_both_heads_and_loop_receive_gradients(self):
        result = self.model(self.text, self.audio, self.speaker)
        result["loss"].backward()
        for name in ["text_head", "wav_head", "speaker_projection"]:
            grad = getattr(self.model, name).weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        loop_grad = self.model.loop_blocks[0].attention.q.weight.grad
        self.assertTrue(torch.isfinite(loop_grad).all() and loop_grad.abs().sum() > 0)

    def test_checkpointing_and_sampling(self):
        self.model.config.num_checkpoints = 2
        result = self.model(self.text, self.audio, self.speaker)
        result["loss"].backward()
        self.assertTrue(torch.isfinite(self.model.loop_blocks[0].attention.q.weight.grad).all())
        self.model.eval()
        codes, ended = self.model.generate(self.text[0].tolist(), self.speaker[0],
                                          max_new_tokens=4, temperature=0.8, top_k=10, top_p=0.8)
        self.assertLessEqual(len(codes), 4)
        self.assertTrue(all(0 <= x < 4096 for x in codes))


if __name__ == "__main__":
    unittest.main()
