"""Old AG backbone; only text supervision and boundary tokens vary."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from src.base_model import AGTTSModel as LegacyModel


class AblationModel(LegacyModel):
    def __init__(self, config, variant):
        super().__init__(config)
        self.variant = variant
        self.text_loss_enabled = variant in ("text", "both")
        self.boundaries = variant in ("tokens", "both")
        # Reserve the same rows/heads in ALL arms so backbone initialization is identical.
        old = self.embedding
        self.text_bos, self.text_eos = old.num_embeddings, old.num_embeddings + 1
        self.audio_bos, self.audio_eos, self.pad = range(old.num_embeddings + 2, old.num_embeddings + 5)
        self.embedding = nn.Embedding(old.num_embeddings + 5, old.embedding_dim, padding_idx=self.pad)
        with torch.no_grad():
            self.embedding.weight[:old.num_embeddings].copy_(old.weight)
        self.text_head = nn.Linear(old.embedding_dim, self.config.vocab_size + 2, bias=False)

    def pack(self, samples, device=None):
        device = device or self.embedding.weight.device
        inputs, texts, audios, starts = [], [], [], []
        for sample in samples:
            text, audio = sample["phone"].to(device), sample["audio"].to(device)
            if self.boundaries:
                ids = torch.cat([text.new_tensor([self.text_bos]), text,
                                 text.new_tensor([self.text_eos, self.audio_bos]),
                                 audio + self.config.vocab_size, text.new_tensor([self.audio_eos])])
                start = len(text) + 2
            else:
                ids = torch.cat([text, text.new_tensor([self.BOS_EOS_token]),
                                 audio + self.config.vocab_size, text.new_tensor([self.BOS_EOS_token])])
                start = len(text)
            tt, at = torch.full_like(ids, -100), torch.full_like(ids, -100)
            if self.boundaries:
                tt[:len(text)] = text
                tt[len(text)] = self.config.vocab_size + 1  # Last text predicts TEXT_EOS.
            else:
                tt[:len(text) - 1] = text[1:]  # No new token is added in the text-only arm.
            at[start:start + len(audio)] = audio
            at[start + len(audio)] = self.BOS_EOS_token - self.config.vocab_size
            inputs.append(ids); texts.append(tt); audios.append(at); starts.append(start)
        return (pad_sequence(inputs, batch_first=True, padding_value=self.pad),
                pad_sequence(texts, batch_first=True, padding_value=-100),
                pad_sequence(audios, batch_first=True, padding_value=-100),
                torch.tensor(starts, device=device))

    def hidden(self, ids):
        x = self.embedding(ids)
        # All padding is on the right; no valid query can attend to it.
        mask = torch.ones(ids.shape[1], ids.shape[1], device=ids.device, dtype=torch.bool).tril()
        for layer in self.blocks:
            x = layer(x, self.pos_emb, mask)
        return self.pre_norm(x)

    def losses(self, samples):
        ids, tt, at, starts = self.pack(samples)
        h = self.hidden(ids)
        z = self.wav_head(h[at != -100]).float()
        targets = at[at != -100]
        audio_sum = F.cross_entropy(z, targets, reduction="sum")
        text_sum = F.cross_entropy(self.text_head(h[tt != -100]).float(), tt[tt != -100], reduction="sum")
        first = self.wav_head(h[torch.arange(len(samples), device=h.device), starts]).float()
        first_targets = torch.stack([x["audio"][0] for x in samples]).to(h.device)
        first_sum = F.cross_entropy(first, first_targets, reduction="sum")
        return dict(audio_sum=audio_sum, audio_count=targets.numel(), text_sum=text_sum,
                    text_count=int((tt != -100).sum()), first_sum=first_sum,
                    first_correct=(first.argmax(-1) == first_targets).sum(),
                    audio_correct=(z.argmax(-1) == targets).sum(), count=len(samples))

    def text_count(self, samples):
        return sum(len(x["phone"]) + (1 if self.boundaries else -1) for x in samples)

    @torch.inference_mode()
    def generate(self, phone, max_tokens=600, seed=()):
        device = self.embedding.weight.device
        if self.boundaries:
            prefix = [self.text_bos] + list(phone) + [self.text_eos, self.audio_bos]
        else:
            prefix = list(phone) + [self.BOS_EOS_token]
        prefix += [x + self.config.vocab_size for x in seed]
        ids = torch.tensor([prefix], device=device)
        codes, stop = list(seed), None
        for _ in range(min(max_tokens - len(codes), self.config.pos_config.max_len - ids.shape[1])):
            token = int(self.wav_head(self.hidden(ids)[0, -1]).float().argmax())
            if token >= 4096:
                stop = token
                break
            codes.append(token)
            ids = torch.cat([ids, ids.new_tensor([[token + self.config.vocab_size]])], dim=1)
        return codes, stop
