"""tts 通过软链 src_ae / src_qt 引用 ae、qt 的核心代码。"""
from pathlib import Path
import sys

TTS_ROOT = str(Path(__file__).resolve().parent.parent)
if TTS_ROOT not in sys.path:
    sys.path.insert(0, TTS_ROOT)

import src_ae
import src_qt

print("src_ae ->", Path(src_ae.__path__[0]).resolve())
print("src_qt ->", Path(src_qt.__path__[0]).resolve())
