"""Phase 4 本地 FastAPI 交互式复盘看板模块（零编译静态前端 + 四项实时操作 + 共享持仓记账）。"""

from typing import Any


def __getattr__(name: str) -> Any:
    """按需懒加载子模块符号，避免 python -m src.web.app / src.web.portfolio 触发 runpy 警告。"""
    if name == "create_app":
        from . import app

        return app.create_app
    if name == "DashboardService":
        from . import service

        return service.DashboardService
    if name in ("get_portfolio_overview", "parse_portfolio_md", "record_trade"):
        from . import portfolio

        return getattr(portfolio, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DashboardService",
    "create_app",
    "get_portfolio_overview",
    "parse_portfolio_md",
    "record_trade",
]
