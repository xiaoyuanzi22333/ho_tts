"""训练、推理共用的拼音前端；词表随 checkpoint 保存。"""
import hashlib
import json
import re
import string
import unicodedata

import cn2an
from pypinyin import Style, lazy_pinyin
from pypinyin.constants import PINYIN_DICT
from pypinyin.contrib.tone_convert import to_tone3


class PinyinTokenizer:
    def __init__(self, tokens=None):
        if tokens is None:
            syllables = set()
            for values in PINYIN_DICT.values():
                for value in values.split(","):
                    phone = to_tone3(value, neutral_tone_with_five=True).replace("ü", "v")
                    if re.fullmatch(r"[a-zv]+[1-5]", phone):
                        syllables.add(phone)
            tokens = ["<pad>", "<unk>", "<bos>", "<eos>", "<sp>"]
            tokens += sorted(syllables) + ["letter:" + c for c in string.ascii_lowercase]
            tokens += list("，。？！；：、")
            # 词组读音可能产生字典单字读音中没有的轻声；追加而不改变已有 ID。
            tokens += sorted({phone[:-1] + "5" for phone in syllables} - set(tokens))
        self.tokens = list(tokens)
        self.token_to_id = {token: i for i, token in enumerate(tokens)}
        self.pad, self.unk, self.bos, self.eos, self.sp = range(5)

    def __len__(self):
        return len(self.tokens)

    def normalize(self, text):
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"#\d+", "", text)
        text = cn2an.transform(text, "an2cn")
        text = text.translate(str.maketrans(",.!?;:", "，。！？；："))
        text = re.sub(r"[\"'“”‘’《》〈〉（）()【】\[\]]", "", text)
        return re.sub(r"[—…\-]+", "，", text).strip()

    def tokenize(self, text):
        text = self.normalize(text)
        units = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True,
                            errors=lambda value: list(value))
        result = []
        for unit in units:
            unit = unit.lower().replace("ü", "v")
            if unit.isspace():
                token = "<sp>"
            elif len(unit) == 1 and unit in string.ascii_lowercase:
                token = "letter:" + unit  # 第一版英文按字母建模，不假装支持英文 G2P。
            else:
                token = unit
            if token not in self.token_to_id:
                raise ValueError(f"未支持的文本单元 {unit!r}，原文：{text}")
            result.append(token)
        if not result:
            raise ValueError("文本转换后为空")
        return result

    def encode(self, text):
        return [self.token_to_id[x] for x in self.tokenize(text)]

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.tokens, ensure_ascii=False).encode()).hexdigest()

    def state_dict(self):
        return {"version": 1, "tokens": self.tokens}

    @classmethod
    def from_state_dict(cls, state):
        if state["version"] != 1:
            raise ValueError("不支持的 tokenizer 版本")
        return cls(state["tokens"])
