"""保留旧入口，但只维护一套训练实现；torchrun 和 accelerate 均可启动。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train_tts import main

if __name__ == "__main__":
    main()
