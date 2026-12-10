"""Phase 4 本地 FastAPI 复盘看板便捷启动脚本（默认监听 127.0.0.1:8866）。"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import uvicorn

from src.config import get_settings
from src.web.app import create_app


def _open_browser_later(url: str, delay_sec: float = 1.2) -> None:
    """服务就绪后自动在系统默认浏览器中打开看板页面。"""
    time.sleep(delay_sec)
    webbrowser.open(url)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="启动本地融合量化 FastAPI 复盘看板")
    parser.add_argument("--host", type=str, default=settings.web_host, help="监听主机，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=settings.web_port, help="监听端口，默认 8866")
    parser.add_argument("--open-browser", action="store_true", help="启动后自动打开默认浏览器")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if args.open_browser:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    app = create_app(settings=settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
