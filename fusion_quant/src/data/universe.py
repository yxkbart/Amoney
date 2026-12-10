"""全市场可交易股票池板块识别与 ST/退市统一过滤策略模块（源头同步与 Stage 1 漏斗共用单一事实规则）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

from src.config import AppSettings
from src.data.normalizer import normalize_symbol

# 沪深主板合法号段前缀
SH_MAIN_BOARD_PREFIXES = ("600", "601", "603", "605")
SZ_MAIN_BOARD_PREFIXES = ("000", "001", "002", "003")
# 创业板（含 300/301 及后续 302 等 30 开头深市号段）
CHINEXT_PREFIXES = ("300", "301", "302")
# 科创板（含 688 及 689 CDR）
STAR_PREFIXES = ("688", "689")
# 北交所号段前缀
BSE_PREFIXES = ("4", "8", "92")

BOARD_LABELS: Dict[str, str] = {
    "sh_main": "沪市主板",
    "sz_main": "深市主板",
    "chinext": "创业板",
    "star": "科创板",
    "bse": "北交所",
    "other": "其他板块",
}

ALL_A_SHARE_BOARDS: Set[str] = {"sh_main", "sz_main", "chinext", "star", "bse"}
MAIN_BOARD_ONLY: Set[str] = {"sh_main", "sz_main"}


@dataclass(frozen=True)
class UniversePolicy:
    """股票池板块准入与 ST 过滤策略配置。"""

    universe_mode: str = "main_board"
    exclude_st: bool = True
    allow_chinext: bool = False
    allow_star: bool = False
    allow_bse: bool = False

    def normalized_mode(self) -> str:
        """规范化股票池模式字符串（支持 main_board / all）。"""
        raw = str(self.universe_mode or "main_board").strip().lower()
        if raw in ("all", "all_a", "full", "market"):
            return "all"
        if raw in ("main_board", "main", "mainboard"):
            return "main_board"
        raise ValueError(f"不支持的 UNIVERSE_MODE 配置: {self.universe_mode}，允许值: main_board / all")

    def allowed_boards(self) -> Set[str]:
        """根据模式与板块放开开关计算当前允许的板块集合。"""
        mode = self.normalized_mode()
        if mode == "all":
            return set(ALL_A_SHARE_BOARDS)
        boards = set(MAIN_BOARD_ONLY)
        if self.allow_chinext:
            boards.add("chinext")
        if self.allow_star:
            boards.add("star")
        if self.allow_bse:
            boards.add("bse")
        return boards

    def describe_scope(self) -> str:
        """返回面向日志与看板展示的中文股票池范围描述。"""
        boards = self.allowed_boards()
        ordered = [BOARD_LABELS[k] for k in ("sh_main", "sz_main", "chinext", "star", "bse") if k in boards]
        if boards == MAIN_BOARD_ONLY:
            board_desc = "沪深主板"
        elif boards == ALL_A_SHARE_BOARDS:
            board_desc = "全市场A股"
        else:
            board_desc = "+".join(ordered)
        st_desc = "（剔除ST/退）" if self.exclude_st else "（含ST）"
        return f"{board_desc}{st_desc}"

    def to_dict(self) -> Dict[str, Any]:
        """序列化策略配置便于写入运行报告与接口响应。"""
        return {
            "universe_mode": self.normalized_mode(),
            "exclude_st": bool(self.exclude_st),
            "allow_chinext": bool(self.allow_chinext),
            "allow_star": bool(self.allow_star),
            "allow_bse": bool(self.allow_bse),
            "allowed_boards": sorted(self.allowed_boards()),
            "scope_label": self.describe_scope(),
        }

    @classmethod
    def from_settings(cls, settings: AppSettings) -> "UniversePolicy":
        """从全局 AppSettings 构造股票池过滤策略。"""
        return cls(
            universe_mode=settings.universe_mode,
            exclude_st=settings.exclude_st,
            allow_chinext=settings.allow_chinext,
            allow_star=settings.allow_star,
            allow_bse=settings.allow_bse,
        )


def classify_stock_board(symbol: str) -> str:
    """
    根据标准化 A 股代码判定所属交易板块：
    - sh_main: 600/601/603/605.SH
    - sz_main: 000/001/002/003.SZ
    - chinext: 300/301/302.SZ（深市 30 开头创业板）
    - star: 688/689.SH（科创板）
    - bse: .BJ 或 4/8/92 开头北交所
    - other: B 股或其他非标准号段
    """
    try:
        norm = normalize_symbol(symbol)
    except ValueError:
        return "other"
    digits, ex = norm.split(".", 1)
    if ex == "SH":
        if digits.startswith(SH_MAIN_BOARD_PREFIXES):
            return "sh_main"
        if digits.startswith(STAR_PREFIXES):
            return "star"
        return "other"
    if ex == "SZ":
        if digits.startswith(SZ_MAIN_BOARD_PREFIXES):
            return "sz_main"
        if digits.startswith(CHINEXT_PREFIXES) or digits.startswith("30"):
            return "chinext"
        return "other"
    if ex == "BJ" or digits.startswith(BSE_PREFIXES):
        return "bse"
    return "other"


def is_st_or_delisting_name(name: str) -> bool:
    """按股票名称判断是否为 ST / *ST / 退市整理警示标的。"""
    upper = str(name or "").upper().replace(" ", "").replace("＊", "*")
    if not upper:
        return False
    return any(tag in upper for tag in ("ST", "*ST", "退市", "退"))


def check_symbol_allowed(
    symbol: str,
    name: str = "",
    policy: UniversePolicy | None = None,
) -> Tuple[bool, List[str]]:
    """
    检查单只股票是否满足股票池板块准入与 ST 剔除策略。

    返回：(是否放行, 拒绝原因列表)。
    """
    pol = policy or UniversePolicy()
    allowed_boards = pol.allowed_boards()
    board = classify_stock_board(symbol)
    reasons: List[str] = []

    if board not in allowed_boards:
        board_cn = BOARD_LABELS.get(board, board)
        reasons.append(f"非目标板块({board_cn}:{board}, 模式={pol.normalized_mode()})")

    if pol.exclude_st and name and is_st_or_delisting_name(name):
        reasons.append(f"ST/退市警示({name})")

    return len(reasons) == 0, reasons


def filter_stock_list_df(
    stock_df: pd.DataFrame | None,
    policy: UniversePolicy | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    对代码表 DataFrame（含 symbol/name 列）执行源头板块与 ST 过滤，返回 (合规子表, 详细过滤统计)。
    """
    pol = policy or UniversePolicy()
    if stock_df is None or stock_df.empty:
        return pd.DataFrame(columns=["symbol", "name"]), {
            "policy": pol.to_dict(),
            "raw_total": 0,
            "kept_count": 0,
            "excluded_count": 0,
            "excluded_by_board": {},
            "excluded_st_count": 0,
            "kept_by_board": {},
        }

    kept_rows: List[Dict[str, str]] = []
    seen: Set[str] = set()
    excluded_by_board: Dict[str, int] = {}
    kept_by_board: Dict[str, int] = {}
    excluded_st_count = 0
    invalid_code_count = 0
    raw_total = 0

    has_name = "name" in stock_df.columns
    for row in stock_df.itertuples(index=False):
        raw_sym = getattr(row, "symbol", "")
        raw_name = str(getattr(row, "name", "") or "").strip() if has_name else ""
        try:
            norm_sym = normalize_symbol(str(raw_sym))
        except ValueError:
            invalid_code_count += 1
            continue
        if norm_sym in seen:
            continue
        seen.add(norm_sym)
        raw_total += 1

        board = classify_stock_board(norm_sym)
        board_ok = board in pol.allowed_boards()
        st_hit = pol.exclude_st and bool(raw_name) and is_st_or_delisting_name(raw_name)

        if not board_ok:
            excluded_by_board[board] = excluded_by_board.get(board, 0) + 1
            continue
        if st_hit:
            excluded_st_count += 1
            continue

        kept_by_board[board] = kept_by_board.get(board, 0) + 1
        kept_rows.append({"symbol": norm_sym, "name": raw_name})

    filtered_df = pd.DataFrame(kept_rows, columns=["symbol", "name"])
    stats: Dict[str, Any] = {
        "policy": pol.to_dict(),
        "raw_total": raw_total,
        "invalid_code_count": invalid_code_count,
        "kept_count": len(filtered_df),
        "excluded_count": raw_total - len(filtered_df),
        "excluded_by_board": excluded_by_board,
        "excluded_st_count": excluded_st_count,
        "kept_by_board": kept_by_board,
    }
    return filtered_df, stats
