"""Fusion Quant 统一本地 Stdio MCP 服务启动入口（供全局 ~/.gemini/config/mcp_config.json 调用）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    main()
