"""沿用 qt 的 AR 层；额外依赖可安装在项目 .deps，不改共享环境。"""
import site
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / ".deps").is_dir():
    site.addsitedir(str(ROOT / ".deps"))
for name in ("src_qt", "src_ae"):
    path = (ROOT / name).resolve()
    if path.is_dir() and str(path) not in __path__:
        __path__.append(str(path))
