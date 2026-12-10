"""共享实盘持仓（../portfolio.md）与交易日志（../trade_log.md）解析、实时估值与原子记账模块。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from src.config import AppSettings, get_settings
from src.data.normalizer import normalize_symbol
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.storage import ParquetDuckDBStore

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

_DEFAULT_HEADER_META = [
    "> **账户特征**：主板权限（`60`/`00` 开头）、单笔交易存在 **5 元最低佣金** 约束  ",
    "> **数据接入**：同花顺 Fuyao API/MCP、本地 `fusion_quant` 量化引擎及看板实时同步",
]

_DEFAULT_RISK_FOOTER = """## 三、仓位红线与硬性风控纪律

- **最低 5 元佣金约束**：单手进出摩擦约 `11 ~ 12 元`，严禁高频碎差价交易。
- **单票与行业集中度**：单一行业/同源赛道敞口严控 `≤ 45%`，严禁满仓单押。
"""


@dataclass
class _LedgerLockState:
    """进程内账本重入锁状态（同一锁文件路径按线程重入深度计数）。"""

    rlock: threading.RLock = field(default_factory=threading.RLock)
    depth: int = 0


_LEDGER_LOCK_REGISTRY_GUARD = threading.Lock()
_LEDGER_LOCK_REGISTRY: Dict[str, _LedgerLockState] = {}


def _get_ledger_lock_state(lock_path: Path) -> _LedgerLockState:
    """按解析后的锁文件绝对路径获取或创建进程内可重入锁状态。"""
    key = str(lock_path.resolve())
    with _LEDGER_LOCK_REGISTRY_GUARD:
        state = _LEDGER_LOCK_REGISTRY.get(key)
        if state is None:
            state = _LedgerLockState()
            _LEDGER_LOCK_REGISTRY[key] = state
        return state


@contextmanager
def _portfolio_file_lock(
    target_path: Path,
    timeout: float = 10.0,
    poll_interval: float = 0.05,
) -> Iterator[None]:
    """
    纯标准库跨进程 + 同进程可重入实盘账本互斥锁：
    - 锁文件固定为 target_path.parent.resolve() / ".portfolio_ledger.lock"，确保临时目录单测天然隔离；
    - 进程内按 resolved lock path 维护 RLock 与线程重入深度计数（仅深度 0→1 加 OS 锁、1→0 释 OS 锁），杜绝 Windows 同进程嵌套自死锁；
    - Windows 下加锁与解锁前均执行 os.lseek(fd, 0, os.SEEK_SET) 并通过 msvcrt.locking 非阻塞轮询，POSIX 下使用 fcntl.flock；超时抛 TimeoutError。
    """
    lock_dir = Path(target_path).parent.resolve()
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".portfolio_ledger.lock"

    eff_timeout = max(0.0, float(timeout))
    eff_poll = max(0.005, float(poll_interval))
    deadline = time.monotonic() + eff_timeout

    state = _get_ledger_lock_state(lock_path)
    remaining_thread = max(0.0, deadline - time.monotonic())
    if not state.rlock.acquire(timeout=remaining_thread):
        raise TimeoutError(f"等待进程内实盘账本锁超时（{eff_timeout:.2f}s）: {lock_path}")

    fd: Optional[int] = None
    os_locked = False
    entered_depth = False
    try:
        if state.depth == 0:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
            if os.fstat(fd).st_size == 0:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    os.write(fd, b"\x00")
                except OSError:
                    # 并发进程可能已在同一瞬间写入占位字节并加锁，后续交由非阻塞加锁轮询仲裁
                    pass

            while True:
                try:
                    if os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os_locked = True
                    break
                except OSError as exc:
                    now = time.monotonic()
                    if now >= deadline:
                        raise TimeoutError(
                            f"等待跨进程实盘账本文件锁超时（{eff_timeout:.2f}s）: {lock_path}"
                        ) from exc
                    time.sleep(min(eff_poll, max(0.001, deadline - now)))

        state.depth += 1
        entered_depth = True
        yield
    finally:
        if entered_depth:
            state.depth -= 1
        if os_locked and fd is not None and state.depth == 0:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError as exc:
                logger.warning("释放实盘账本文件锁失败 (%s): %s", lock_path, exc)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        state.rlock.release()


def _atomic_write_text(path: Path, content: str, retries: int = 3) -> None:
    """使用临时文件 + os.replace 原子写入文本，防止并发或中断导致档案半写损坏。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                raise
            time.sleep(0.1 * (attempt + 1))


def _strip_md_formatting(text: str) -> str:
    """去除单元格常见的加粗、反引号、删除线与多余空白。"""
    s = str(text or "").strip()
    s = s.replace("**", "").replace("`", "").replace("~~", "")
    return s.strip()


def _parse_first_float(text: str, default: float = 0.0) -> float:
    """从含千分位逗号、元/% 等修饰符的 Markdown 单元格中提取首个浮点数。"""
    cleaned = _strip_md_formatting(text).replace(",", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        return default
    try:
        return float(m.group(0))
    except ValueError:
        return default


def _parse_two_numbers(text: str) -> Tuple[float, float]:
    """解析形如 `100 / 100 股` 或 `33.000 / 22.950` 的双数值单元格。"""
    cleaned = _strip_md_formatting(text).replace(",", "")
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        val = float(nums[0])
        return val, val
    return 0.0, 0.0


def _split_md_table_row(line: str) -> List[str]:
    """切分标准 Markdown 表格行（首尾为 |），保留单元格文本。"""
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    inner = stripped.strip("|")
    return [c.strip() for c in inner.split("|")]


def _fmt_money(val: float) -> str:
    """格式化金额为带千分位两位小数字符串。"""
    return f"{float(val):,.2f}"


@dataclass
class HoldingPosition:
    """单只实盘持仓明细。"""

    symbol: str
    name: str
    industry: str = "未分类"
    shares: int = 0
    available_shares: int = 0
    cost_price: float = 0.0
    current_price: float = 0.0
    market_value: float = 0.0
    weight_pct: float = 0.0
    note: str = ""
    pct_chg_1d: Optional[float] = None
    quote_source: str = "portfolio_md"

    @property
    def cost_value(self) -> float:
        return round(self.cost_price * self.shares, 2)

    @property
    def unrealized_pnl(self) -> float:
        return round((self.current_price - self.cost_price) * self.shares, 2)

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.cost_price <= 0 or self.shares <= 0:
            return 0.0
        return round((self.current_price - self.cost_price) / self.cost_price * 100.0, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "industry": self.industry,
            "shares": int(self.shares),
            "available_shares": int(self.available_shares),
            "cost_price": round(float(self.cost_price), 4),
            "current_price": round(float(self.current_price), 4),
            "market_value": round(float(self.market_value), 2),
            "weight_pct": round(float(self.weight_pct), 2),
            "unrealized_pnl": self.unrealized_pnl,
            "unrealized_pnl_pct": self.unrealized_pnl_pct,
            "pct_chg_1d": round(float(self.pct_chg_1d), 2) if self.pct_chg_1d is not None else None,
            "quote_source": self.quote_source,
            "note": self.note,
        }


@dataclass
class PortfolioDocument:
    """完整对应 ../portfolio.md 的内存结构化模型（保证无损往返写盘）。"""

    title: str = "# 实盘账户持仓与风控档案（Portfolio）"
    sync_time: str = ""
    sync_note: str = "实盘账户同步"
    header_meta_lines: List[str] = field(default_factory=lambda: list(_DEFAULT_HEADER_META))
    total_assets: float = 0.0
    available_cash: float = 0.0
    market_value: float = 0.0
    realized_pnl: float = 0.0
    realized_pnl_pct: Optional[float] = None
    total_assets_note: str = "由实盘持仓与可用资金实时汇总"
    cash_note: str = "可用现金（含逆回购本金）"
    market_value_note: str = ""
    realized_pnl_note: str = "账户参考累计已实现盈亏"
    holdings: List[HoldingPosition] = field(default_factory=list)
    closed_raw_rows: List[str] = field(default_factory=list)
    footer_markdown: str = _DEFAULT_RISK_FOOTER
    exists: bool = False


def parse_portfolio_md(portfolio_path: str | Path) -> PortfolioDocument:
    """
    只读解析根目录共享的 ../portfolio.md：
    - 兼容当前真实空仓格式、多股持仓格式以及带删除线的历史清仓记录行；
    - 保留全部头部说明与 `## 三、...` 之后的风控正文段落，支持无损原子写回。
    """
    path = Path(portfolio_path)
    doc = PortfolioDocument()
    if not path.exists():
        return doc

    raw_text = path.read_text(encoding="utf-8")
    doc.exists = True
    lines = raw_text.splitlines()

    # 1. 提取标题与头部引用元信息
    header_meta: List[str] = []
    in_header = True
    for line in lines:
        s = line.strip()
        if s.startswith("# ") and in_header:
            doc.title = s
            continue
        if s.startswith("## "):
            in_header = False
            break
        if in_header and s.startswith(">"):
            if "最新同步时点" in s:
                m_time = re.search(r"`([^`]+)`", s)
                if m_time:
                    doc.sync_time = m_time.group(1).strip()
                m_note = re.search(r"（([^）]+)）", s)
                if m_note:
                    doc.sync_note = m_note.group(1).strip()
            else:
                header_meta.append(line)
    if header_meta:
        doc.header_meta_lines = header_meta

    # 2. 按二级标题分段，完整保留第三节及以后的风控纪律文本
    sec_starts: List[Tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if line.strip().startswith("## "):
            sec_starts.append((idx, line.strip()))

    def _slice_section(keyword: str) -> List[str]:
        for i, (start_idx, heading) in enumerate(sec_starts):
            if keyword in heading:
                end_idx = sec_starts[i + 1][0] if i + 1 < len(sec_starts) else len(lines)
                return lines[start_idx:end_idx]
        return []

    # 保留 "## 三、" 或首个不属于资金/持仓的后续全部章节
    footer_idx: Optional[int] = None
    for start_idx, heading in sec_starts:
        if "三、" in heading or ("资金总览" not in heading and "持仓明细" not in heading):
            footer_idx = start_idx
            break
    if footer_idx is not None:
        doc.footer_markdown = "\n".join(lines[footer_idx:]).strip()

    # 3. 解析「一、账户资金总览」表格
    sec1_lines = _slice_section("资金总览")
    for line in sec1_lines:
        cells = _split_md_table_row(line)
        if len(cells) < 3:
            continue
        label = _strip_md_formatting(cells[0])
        if not label or label == "资产项目" or set(label) <= {"-", ":", " "}:
            continue
        val_num = _parse_first_float(cells[1], default=0.0)
        pct_text = _strip_md_formatting(cells[2])
        note_text = cells[3].strip() if len(cells) >= 4 else ""

        if "总资产" in label:
            doc.total_assets = val_num
            if note_text:
                doc.total_assets_note = note_text
        elif "可用资金" in label:
            doc.available_cash = val_num
            if note_text:
                doc.cash_note = note_text
        elif "持仓总市值" in label or "总市值" in label:
            doc.market_value = val_num
            if note_text:
                doc.market_value_note = note_text
        elif "累计盈亏" in label or "已实现" in label:
            doc.realized_pnl = val_num
            if "%" in pct_text:
                doc.realized_pnl_pct = _parse_first_float(pct_text, default=0.0)
            if note_text:
                doc.realized_pnl_note = note_text

    # 4. 解析「二、当前持仓明细」表格
    sec2_lines = _slice_section("持仓明细")
    holdings: List[HoldingPosition] = []
    closed_rows: List[str] = []
    for line in sec2_lines:
        cells = _split_md_table_row(line)
        if len(cells) < 6:
            continue
        code_raw = _strip_md_formatting(cells[0])
        name_raw = cells[1].strip()
        if not code_raw or code_raw == "证券代码" or set(code_raw) <= {"-", ":", " "}:
            continue
        # 跳过空仓占位行
        if code_raw in ("—", "-", "--") or "当前空仓" in name_raw:
            continue

        shares_f, avail_f = _parse_two_numbers(cells[3])
        shares_int = int(round(shares_f))
        avail_int = int(round(avail_f))

        # 已清仓历史行（保留原样以便无损写盘，不计入当前在持）
        if shares_int <= 0 or "~~" in name_raw or "已清" in name_raw:
            closed_rows.append(line.strip())
            continue

        try:
            norm_sym = normalize_symbol(code_raw)
        except ValueError:
            norm_sym = code_raw.upper()

        cost_p, curr_p = _parse_two_numbers(cells[4])
        mv = _parse_first_float(cells[5], default=round(curr_p * shares_int, 2))
        if mv <= 0 and curr_p > 0:
            mv = round(curr_p * shares_int, 2)
        wt = _parse_first_float(cells[6], default=0.0) if len(cells) >= 7 else 0.0
        note_val = cells[7].strip() if len(cells) >= 8 else ""

        holdings.append(
            HoldingPosition(
                symbol=norm_sym,
                name=_strip_md_formatting(name_raw),
                industry=_strip_md_formatting(cells[2]) or "未分类",
                shares=shares_int,
                available_shares=avail_int,
                cost_price=round(cost_p, 4),
                current_price=round(curr_p if curr_p > 0 else cost_p, 4),
                market_value=round(mv, 2),
                weight_pct=round(wt, 2),
                note=note_val,
            )
        )

    doc.holdings = holdings
    doc.closed_raw_rows = closed_rows

    # 兜底一致性：若持仓市值与在持合计不符且有持仓，以明细之和为基准同步
    if doc.holdings and doc.market_value <= 0:
        doc.market_value = round(sum(h.market_value for h in doc.holdings), 2)
    if doc.total_assets <= 0 and (doc.available_cash > 0 or doc.market_value > 0):
        doc.total_assets = round(doc.available_cash + doc.market_value, 2)
    return doc


def render_portfolio_md(doc: PortfolioDocument) -> str:
    """将结构化 PortfolioDocument 渲染为规范、可读的 Markdown 文本。"""
    sync_ts = doc.sync_time or datetime.now(TZ_SH).strftime("%Y-%m-%d %H:%M")
    total_assets = round(max(0.0, doc.available_cash + doc.market_value), 2)
    doc.total_assets = total_assets

    cash_pct = round(doc.available_cash / total_assets * 100.0, 1) if total_assets > 0 else 0.0
    mv_pct = round(doc.market_value / total_assets * 100.0, 1) if total_assets > 0 else 0.0
    pnl_pct_str = f"`{doc.realized_pnl_pct:+.2f}%`" if doc.realized_pnl_pct is not None else "`—`"

    mv_note = doc.market_value_note
    if not mv_note:
        mv_note = "**当前空仓**" if not doc.holdings else f"当前持有 **{len(doc.holdings)} 只** 标的"

    lines: List[str] = [
        doc.title,
        "",
        f"> **最新同步时点**：`{sync_ts}`（{doc.sync_note}）  ",
    ]
    for meta in doc.header_meta_lines:
        lines.append(meta)

    lines.extend(
        [
            "",
            "---",
            "",
            "## 一、账户资金总览",
            "",
            "| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |",
            "| :--- | :---: | :---: | :--- |",
            f"| **最新实盘总资产** | **{_fmt_money(total_assets)}** | `100.0%` | {doc.total_assets_note} |",
            f"| **可用资金（含逆回购本金）** | **{_fmt_money(doc.available_cash)}** | **`{cash_pct:.1f}%`** | {doc.cash_note} |",
            f"| **持仓总市值** | **{_fmt_money(doc.market_value)}** | **`{mv_pct:.1f}%`** | {mv_note} |",
            f"| **已实现/参考累计盈亏** | **{_fmt_money(doc.realized_pnl)}** | **{pnl_pct_str}** | {doc.realized_pnl_note} |",
            "",
            "---",
            "",
            "## 二、当前持仓明细",
            "",
            "| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    if not doc.holdings:
        lines.append(
            "| — | **当前空仓** | — | `0 / 0 股` | — | `0.00 元` | `0.0%` | 账户全部资金处于可用现金状态，等待高胜率信号触发 |"
        )
    else:
        for h in doc.holdings:
            wt = round(h.market_value / total_assets * 100.0, 1) if total_assets > 0 else 0.0
            h.weight_pct = wt
            safe_note = (h.note or "持有观察").replace("|", "｜").replace("\n", " ")
            lines.append(
                f"| `{h.symbol}` | **{h.name}** | {h.industry} | "
                f"`{h.shares} / {h.available_shares} 股` | "
                f"`{h.cost_price:.3f} / {h.current_price:.3f}` | "
                f"`{_fmt_money(h.market_value)} 元` | `{wt:.1f}%` | {safe_note} |"
            )

    for closed_line in doc.closed_raw_rows:
        lines.append(closed_line)

    if doc.footer_markdown.strip():
        lines.extend(["", "---", "", doc.footer_markdown.strip()])

    return "\n".join(lines).rstrip() + "\n"


_TRADE_BULLET_RE = re.compile(
    r"^\[(?P<time>\d{2}:\d{2})\s+实盘(?P<side>买入|卖出)\]\s+"
    r"(?P<symbol>[0-9]{6}\.(?:SH|SZ|BJ))\s*(?P<name>[^：:]*)[：:]\s*"
    r"成交价\s*(?P<price>[0-9.,]+)\s*[×xX*]\s*(?P<shares>[0-9,]+)\s*股"
    r"（成交额\s*(?P<amount>[0-9.,]+)\s*元，费用\s*(?P<fee>[0-9.,]+)\s*元"
    r"(?:｜本次实现盈亏\s*(?P<pnl>[-+0-9.,]+)\s*元)?）"
)


def parse_trade_log_detail(
    trade_log_path: str | Path,
    limit_sections: int = 12,
    limit_trades: int = 50,
) -> Dict[str, Any]:
    """
    只读解析 ../trade_log.md，同时提取：
    1. trade_records：由实盘原子记账写入的结构化成交流水；
    2. journal_sections：按日期倒序的完整投研/成交分节日志。
    """
    path = Path(trade_log_path)
    if not path.exists():
        return {
            "exists": False,
            "path": str(path),
            "trade_records": [],
            "journal_sections": [],
        }

    lines = path.read_text(encoding="utf-8").splitlines()
    trade_records: List[Dict[str, Any]] = []
    journal_sections: List[Dict[str, Any]] = []

    cur_heading: Optional[str] = None
    cur_date: str = ""
    cur_bullets: List[str] = []

    def _flush_section() -> None:
        if cur_heading and len(journal_sections) < limit_sections:
            journal_sections.append(
                {
                    "date": cur_date,
                    "heading": cur_heading,
                    "bullets": list(cur_bullets[:10]),
                    "total_bullets": len(cur_bullets),
                }
            )

    for raw_line in lines:
        s = raw_line.strip()
        if s.startswith("## "):
            _flush_section()
            cur_heading = s[3:].strip()
            dm = re.match(r"(\d{4}-\d{2}-\d{2})", cur_heading)
            cur_date = dm.group(1) if dm else ""
            cur_bullets = []
            continue

        if not cur_heading or not s.startswith("- "):
            continue

        clean_bullet = _strip_md_formatting(s[2:])
        if not clean_bullet:
            continue
        cur_bullets.append(clean_bullet)

        if len(trade_records) < limit_trades:
            m = _TRADE_BULLET_RE.match(clean_bullet)
            if m:
                note_m = re.search(r"｜备注：(.+?)(?:。)?$", clean_bullet)
                cash_m = re.search(r"可用资金\s*([0-9.,]+)\s*元", clean_bullet)
                assets_m = re.search(r"总资产\s*([0-9.,]+)\s*元", clean_bullet)
                trade_records.append(
                    {
                        "trade_date": cur_date,
                        "trade_time": m.group("time"),
                        "side": "buy" if m.group("side") == "买入" else "sell",
                        "side_label": m.group("side"),
                        "symbol": m.group("symbol"),
                        "name": m.group("name").strip(),
                        "price": _parse_first_float(m.group("price")),
                        "shares": int(round(_parse_first_float(m.group("shares")))),
                        "amount": _parse_first_float(m.group("amount")),
                        "total_fee": _parse_first_float(m.group("fee")),
                        "realized_pnl": (
                            _parse_first_float(m.group("pnl")) if m.group("pnl") is not None else None
                        ),
                        "cash_after": _parse_first_float(cash_m.group(1)) if cash_m else None,
                        "total_assets_after": _parse_first_float(assets_m.group(1)) if assets_m else None,
                        "note": note_m.group(1).strip() if note_m else "",
                        "raw": clean_bullet,
                    }
                )

    _flush_section()
    return {
        "exists": True,
        "path": str(path),
        "trade_count": len(trade_records),
        "section_count": len(journal_sections),
        "trade_records": trade_records,
        "journal_sections": journal_sections,
    }


def parse_trade_log_recent(trade_log_path: str | Path, limit: int = 6) -> List[Dict[str, str]]:
    """只读提取 ../trade_log.md 最近若干条二级日期标题与首句摘要，供看板快速回显。"""
    path = Path(trade_log_path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    entries: List[Dict[str, str]] = []
    cur_heading: Optional[str] = None
    cur_summary: List[str] = []

    def _flush() -> None:
        if cur_heading:
            entries.append(
                {
                    "heading": cur_heading,
                    "summary": " ".join(cur_summary)[:220],
                }
            )

    for line in lines:
        s = line.strip()
        if s.startswith("## "):
            _flush()
            if len(entries) >= limit:
                return entries
            cur_heading = s[3:].strip()
            cur_summary = []
        elif cur_heading and s.startswith("- ") and len(cur_summary) < 2:
            cur_summary.append(_strip_md_formatting(s[2:]))
    _flush()
    return entries[:limit]


def _append_trade_log_entry_unlocked(
    trade_log_path: str | Path,
    trade_date: str,
    side: str,
    symbol: str,
    name: str,
    price: float,
    shares: int,
    amount: float,
    total_fee: float,
    realized_pnl_delta: Optional[float],
    cash_after: float,
    total_assets_after: float,
    note: str = "",
) -> None:
    """内部无锁实现：将最新实盘成交原子写入 ../trade_log.md 顶部（调用方需已持有账本互斥锁）。"""
    path = Path(trade_log_path)
    now_hm = datetime.now(TZ_SH).strftime("%H:%M")
    side_cn = "买入" if side == "buy" else "卖出"
    pnl_part = f"｜本次实现盈亏 `{realized_pnl_delta:+.2f} 元`" if realized_pnl_delta is not None else ""
    note_part = f"｜备注：{note.strip()}" if note and note.strip() else ""

    bullet = (
        f"- **[{now_hm} 实盘{side_cn}] `{symbol}` {name}**："
        f"成交价 **`{price:.3f}`** × **`{shares} 股`**（成交额 `{_fmt_money(amount)} 元`，费用 `{total_fee:.2f} 元`{pnl_part}）；"
        f"成交后可用资金 `{_fmt_money(cash_after)} 元` / 总资产 `{_fmt_money(total_assets_after)} 元`{note_part}。"
    )
    section_title = f"## {trade_date}（实盘成交记账）"

    if not path.exists():
        content = (
            "# 投研决策与个股跟踪日志（Trade Log）\n\n"
            "> **格式规范**：按日期倒序记录，仅保留核心定性、财务底牌、关键技术锚点与可执行触发价位。\n\n"
            "---\n\n"
            f"{section_title}\n\n"
            f"{bullet}\n"
        )
        _atomic_write_text(path, content)
        return

    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    # 若当日已有专属实盘成交记账节，直接在该节标题下方置顶追加
    for idx, line in enumerate(lines):
        if line.strip() == section_title:
            insert_pos = idx + 1
            while insert_pos < len(lines) and lines[insert_pos].strip() == "":
                insert_pos += 1
            new_lines = lines[: idx + 1] + ["", bullet] + lines[insert_pos:]
            _atomic_write_text(path, "\n".join(new_lines).rstrip() + "\n")
            return

    # 否则插入在首个 `---` 分隔线之后、第一条历史 `## ` 之前
    insert_after = -1
    for idx, line in enumerate(lines):
        if line.strip() == "---":
            insert_after = idx
            break
    if insert_after >= 0:
        head = lines[: insert_after + 1]
        tail = lines[insert_after + 1 :]
        while tail and tail[0].strip() == "":
            tail.pop(0)
        new_lines = head + ["", section_title, "", bullet, "", "---", ""] + tail
    else:
        new_lines = lines + ["", "---", "", section_title, "", bullet]

    _atomic_write_text(path, "\n".join(new_lines).rstrip() + "\n")


def append_trade_log_entry(
    trade_log_path: str | Path,
    trade_date: str,
    side: str,
    symbol: str,
    name: str,
    price: float,
    shares: int,
    amount: float,
    total_fee: float,
    realized_pnl_delta: Optional[float],
    cash_after: float,
    total_assets_after: float,
    note: str = "",
) -> None:
    """带跨进程互斥锁封装：将最新实盘成交原子写入 ../trade_log.md 顶部（绝不破坏历史日志）。"""
    path = Path(trade_log_path)
    with _portfolio_file_lock(path):
        _append_trade_log_entry_unlocked(
            trade_log_path=path,
            trade_date=trade_date,
            side=side,
            symbol=symbol,
            name=name,
            price=price,
            shares=shares,
            amount=amount,
            total_fee=total_fee,
            realized_pnl_delta=realized_pnl_delta,
            cash_after=cash_after,
            total_assets_after=total_assets_after,
            note=note,
        )


def get_portfolio_overview(
    settings: AppSettings | None = None,
    refresh_quotes: bool = False,
    fuyao_provider: FuyaoProvider | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
) -> Dict[str, Any]:
    """
    获取看板顶部资产卡片与持仓明细数据：
    - 默认只读解析 ../portfolio.md 与 ../trade_log.md；
    - refresh_quotes=True 且存在持仓时，优先走 Fuyao 行情快照（失败回退本地 Parquet 收盘价）计算实时市值与浮盈亏。
    """
    cfg = settings or get_settings()
    doc = parse_portfolio_md(cfg.portfolio_md_path)
    recent_logs = parse_trade_log_recent(cfg.trade_log_md_path, limit=5)

    quote_status = "static_md"
    quote_provider = "portfolio_md"
    quote_timestamp: Any = None

    if doc.holdings and refresh_quotes:
        symbols = [h.symbol for h in doc.holdings]
        snap_map: Dict[str, Dict[str, Any]] = {}

        owns_fuyao = False
        active_fuyao = fuyao_provider
        if active_fuyao is None and cfg.fuyao_api_key.strip():
            active_fuyao = FuyaoProvider(
                api_key=cfg.fuyao_api_key.strip(),
                api_base=cfg.fuyao_api_base,
                timeout_sec=cfg.fuyao_timeout_sec,
                min_interval_sec=cfg.fuyao_min_interval_sec,
            )
            owns_fuyao = True

        if active_fuyao is not None:
            try:
                snap_map = active_fuyao.fetch_prices_snapshot(symbols)
                if snap_map:
                    quote_status = "live_fuyao"
                    quote_provider = "fuyao"
            except Exception as exc:
                logger.warning("Fuyao 持仓实时快照拉取失败，将回退本地 Parquet/档案价: %s", exc)
                quote_status = "fallback_local"
            finally:
                if owns_fuyao:
                    active_fuyao.close()

        # 缺失快照的持仓尝试从本地 Parquet 补最新收盘价
        missing_syms = [s for s in symbols if s not in snap_map]
        local_close_map: Dict[str, float] = {}
        if missing_syms:
            try:
                p_store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
                bars = p_store.query_daily_bars(symbols=missing_syms, include_turnover_rate=False)
                if not bars.empty:
                    latest = bars.sort_values("dt").groupby("symbol", as_index=False).last()
                    for _, row in latest.iterrows():
                        local_close_map[str(row["symbol"])] = float(row["close"])
            except Exception as exc:
                logger.warning("本地 Parquet 补全持仓收盘价失败: %s", exc)

        for h in doc.holdings:
            snap = snap_map.get(h.symbol)
            if snap and isinstance(snap.get("last_price"), (int, float)) and float(snap["last_price"]) > 0:
                h.current_price = round(float(snap["last_price"]), 4)
                if isinstance(snap.get("price_change_ratio_pct"), (int, float)):
                    h.pct_chg_1d = float(snap["price_change_ratio_pct"])
                h.quote_source = "fuyao"
                quote_timestamp = snap.get("timestamp") or quote_timestamp
            elif h.symbol in local_close_map and local_close_map[h.symbol] > 0:
                h.current_price = round(local_close_map[h.symbol], 4)
                h.quote_source = "local_parquet"
                if quote_status == "static_md":
                    quote_status = "local_parquet"
                    quote_provider = "local_parquet"
            h.market_value = round(h.current_price * h.shares, 2)

        doc.market_value = round(sum(h.market_value for h in doc.holdings), 2)
        doc.total_assets = round(doc.available_cash + doc.market_value, 2)
        for h in doc.holdings:
            h.weight_pct = round(h.market_value / doc.total_assets * 100.0, 2) if doc.total_assets > 0 else 0.0

    total_unrealized = round(sum(h.unrealized_pnl for h in doc.holdings), 2)
    total_cost = round(sum(h.cost_value for h in doc.holdings), 2)
    unrealized_pct = round(total_unrealized / total_cost * 100.0, 2) if total_cost > 0 else 0.0
    position_ratio = round(doc.market_value / doc.total_assets * 100.0, 2) if doc.total_assets > 0 else 0.0

    return {
        "exists": doc.exists,
        "portfolio_path": str(cfg.portfolio_md_path),
        "trade_log_path": str(cfg.trade_log_md_path),
        "sync_time": doc.sync_time,
        "sync_note": doc.sync_note,
        "quote_status": quote_status,
        "quote_provider": quote_provider,
        "quote_timestamp": quote_timestamp,
        "summary": {
            "total_assets": round(doc.total_assets, 2),
            "available_cash": round(doc.available_cash, 2),
            "market_value": round(doc.market_value, 2),
            "position_count": len(doc.holdings),
            "position_ratio_pct": position_ratio,
            "cash_ratio_pct": round(100.0 - position_ratio, 2) if doc.total_assets > 0 else 0.0,
            "unrealized_pnl": total_unrealized,
            "unrealized_pnl_pct": unrealized_pct,
            "realized_pnl": round(doc.realized_pnl, 2),
            "realized_pnl_pct": doc.realized_pnl_pct,
        },
        "holdings": [h.to_dict() for h in doc.holdings],
        "closed_count": len(doc.closed_raw_rows),
        "closed_rows": list(doc.closed_raw_rows),
        "recent_trade_logs": recent_logs,
    }


def record_trade(
    side: str,
    symbol: str,
    price: float,
    shares: int,
    note: str = "",
    name: str = "",
    industry: str = "",
    trade_date: str | None = None,
    portfolio_path: str | Path | None = None,
    trade_log_path: str | Path | None = None,
    settings: AppSettings | None = None,
    commission_rate: float | None = None,
    min_commission: float | None = None,
    stamp_duty_sell: float | None = None,
    transfer_fee_rate: float | None = None,
    allow_negative_cash: bool = False,
) -> Dict[str, Any]:
    """
    记录一笔实盘买入或卖出成交，并原子同步更新 ../portfolio.md 与 ../trade_log.md：
    - 买入：按统一配置的佣金（含最低佣金门槛）+ 过户费扣减可用资金，加权更新摊薄成本（新增股数 T+1 冻结）；
    - 卖出：校验持仓充足，计提佣金 + 印花税 + 过户费，回笼现金并累计已实现盈亏；
    - 清仓：自动转入清仓记录行并保留全部历史清仓与风控纪律段落。
    """
    clean_side = str(side or "").strip().lower()
    if clean_side not in ("buy", "sell"):
        raise ValueError(f"交易方向 side 必须为 'buy' 或 'sell'，当前收到: {side!r}")

    norm_sym = normalize_symbol(symbol)
    px = float(price)
    qty = int(shares)
    if px <= 0:
        raise ValueError(f"成交价格必须大于 0，当前收到: {price}")
    if qty <= 0:
        raise ValueError(f"成交股数必须为正整数，当前收到: {shares}")

    cfg = settings or get_settings()
    rcfg = cfg.small_cap_risk
    eff_commission_rate = float(rcfg.commission_rate if commission_rate is None else commission_rate)
    eff_min_commission = float(rcfg.min_commission if min_commission is None else min_commission)
    eff_stamp_duty_sell = float(rcfg.stamp_duty_rate if stamp_duty_sell is None else stamp_duty_sell)
    eff_transfer_fee_rate = float(rcfg.transfer_fee_rate if transfer_fee_rate is None else transfer_fee_rate)
    p_path = Path(portfolio_path) if portfolio_path is not None else cfg.portfolio_md_path
    t_path = Path(trade_log_path) if trade_log_path is not None else cfg.trade_log_md_path

    now_sh = datetime.now(TZ_SH)
    eff_date = (trade_date or now_sh.strftime("%Y-%m-%d")).strip()[:10]
    sync_ts = f"{eff_date} {now_sh.strftime('%H:%M')}"

    amount = round(px * qty, 2)
    commission = round(max(eff_min_commission, amount * eff_commission_rate), 2)
    transfer_fee = round(amount * eff_transfer_fee_rate, 2)
    stamp_duty = round(amount * eff_stamp_duty_sell, 2) if clean_side == "sell" else 0.0
    total_fee = round(commission + transfer_fee + stamp_duty, 2)

    # 单把跨进程互斥锁串行包裹 portfolio.md 读→改→原子写 + trade_log.md 追记全过程
    with _portfolio_file_lock(p_path):
        doc = parse_portfolio_md(p_path)

        existing_idx = next((i for i, h in enumerate(doc.holdings) if h.symbol == norm_sym), None)
        realized_delta: Optional[float] = None
        stock_name = (name or "").strip()
        stock_industry = (industry or "").strip()

        if clean_side == "buy":
            total_outlay = round(amount + total_fee, 2)
            if not allow_negative_cash and doc.available_cash + 1e-6 < total_outlay:
                raise ValueError(
                    f"可用资金不足：当前可用 {doc.available_cash:.2f} 元，买入 {norm_sym} {qty} 股含费用需 {total_outlay:.2f} 元"
                )
            doc.available_cash = round(doc.available_cash - total_outlay, 2)

            if existing_idx is not None:
                pos = doc.holdings[existing_idx]
                new_shares = pos.shares + qty
                # 含买入手续费摊入持仓成本
                total_cost = pos.cost_price * pos.shares + total_outlay
                pos.cost_price = round(total_cost / new_shares, 4)
                pos.shares = new_shares
                pos.current_price = round(px, 4)
                pos.market_value = round(pos.current_price * pos.shares, 2)
                if stock_name:
                    pos.name = stock_name
                if stock_industry:
                    pos.industry = stock_industry
                if note.strip():
                    pos.note = note.strip()
                stock_name = pos.name
            else:
                stock_name = stock_name or norm_sym
                stock_industry = stock_industry or "待归类"
                unit_cost = round(total_outlay / qty, 4)
                doc.holdings.append(
                    HoldingPosition(
                        symbol=norm_sym,
                        name=stock_name,
                        industry=stock_industry,
                        shares=qty,
                        available_shares=0,  # A 股 T+1：当日新买入次交易日可用
                        cost_price=unit_cost,
                        current_price=round(px, 4),
                        market_value=round(px * qty, 2),
                        note=note.strip() or f"{eff_date} 买入建仓 {qty} 股",
                    )
                )
            doc.sync_note = f"实盘买入 {norm_sym} {stock_name} {qty} 股 @ {px:.3f}"
        else:
            if existing_idx is None:
                raise ValueError(f"当前未持有 {norm_sym}，无法执行卖出记账")
            pos = doc.holdings[existing_idx]
            if qty > pos.shares:
                raise ValueError(f"卖出股数（{qty}）超过当前持仓（{pos.shares} 股）")

            stock_name = stock_name or pos.name
            net_proceeds = round(amount - total_fee, 2)
            realized_delta = round((px - pos.cost_price) * qty - total_fee, 2)
            doc.available_cash = round(doc.available_cash + net_proceeds, 2)
            doc.realized_pnl = round(doc.realized_pnl + realized_delta, 2)

            remaining = pos.shares - qty
            if remaining == 0:
                doc.holdings.pop(existing_idx)
                closed_note = (
                    f"**{eff_date[5:].replace('-', '/')} 已清仓**（成交价 `{px:.3f}`，回笼 `{_fmt_money(net_proceeds)} 元`，"
                    f"实现盈亏 `{realized_delta:+.2f} 元`"
                    + (f"；{note.strip()}" if note.strip() else "")
                    + "）"
                )
                closed_row = (
                    f"| `{norm_sym}` | ~~{stock_name}~~（已清） | {pos.industry} | `0 / 0 股` | "
                    f"`{pos.cost_price:.3f} / {px:.3f}` | `0.00 元` | `0.0%` | {closed_note} |"
                )
                doc.closed_raw_rows.insert(0, closed_row)
                doc.sync_note = f"实盘清仓 {norm_sym} {stock_name} {qty} 股 @ {px:.3f}"
            else:
                pos.shares = remaining
                pos.available_shares = max(0, min(remaining, pos.available_shares - qty))
                pos.current_price = round(px, 4)
                pos.market_value = round(pos.current_price * pos.shares, 2)
                if note.strip():
                    pos.note = note.strip()
                doc.sync_note = f"实盘减仓 {norm_sym} {stock_name} {qty} 股 @ {px:.3f}"

        # 重新汇总总市值与总资产
        doc.market_value = round(sum(h.market_value for h in doc.holdings), 2)
        doc.total_assets = round(doc.available_cash + doc.market_value, 2)
        doc.sync_time = sync_ts
        doc.total_assets_note = f"最近成交同步：{doc.sync_note}"
        doc.cash_note = f"最新可用现金（本次费用 `{total_fee:.2f} 元`）"
        doc.market_value_note = (
            "**当前空仓**" if not doc.holdings else f"当前持有 **{len(doc.holdings)} 只** 标的"
        )

        rendered = render_portfolio_md(doc)
        _atomic_write_text(p_path, rendered)

        _append_trade_log_entry_unlocked(
            trade_log_path=t_path,
            trade_date=eff_date,
            side=clean_side,
            symbol=norm_sym,
            name=stock_name,
            price=px,
            shares=qty,
            amount=amount,
            total_fee=total_fee,
            realized_pnl_delta=realized_delta,
            cash_after=doc.available_cash,
            total_assets_after=doc.total_assets,
            note=note,
        )

        # 在锁内读取刚提交的资产快照，保证返回结果与本次写入严格一致
        updated_cfg = cfg.model_copy(update={"portfolio_md_path": p_path, "trade_log_md_path": t_path})
        overview = get_portfolio_overview(settings=updated_cfg, refresh_quotes=False)
    return {
        "status": "recorded",
        "trade": {
            "trade_date": eff_date,
            "side": clean_side,
            "symbol": norm_sym,
            "name": stock_name,
            "price": round(px, 4),
            "shares": qty,
            "amount": amount,
            "fees": {
                "commission": commission,
                "transfer_fee": transfer_fee,
                "stamp_duty": stamp_duty,
                "total_fee": total_fee,
            },
            "realized_pnl_delta": realized_delta,
            "note": note.strip(),
        },
        "portfolio": overview,
    }


def main() -> None:
    """统一实盘持仓查看与成交原子记账 CLI（python -m src.web.portfolio ...）。"""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="实盘账户持仓解析与成交原子记账工具（同步更新 ../portfolio.md 与 ../trade_log.md）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="查看当前账户资产卡片与持仓明细")
    p_status.add_argument("--refresh-quotes", action="store_true", help="走 Fuyao 快照刷新实时现价与浮盈亏")
    p_status.add_argument("--portfolio-path", type=str, default="", help="可选覆盖 portfolio.md 路径")
    p_status.add_argument("--trade-log-path", type=str, default="", help="可选覆盖 trade_log.md 路径")

    p_rec = sub.add_parser("record", help="记录一笔实盘买入/卖出成交并原子写回档案与日志")
    p_rec.add_argument("--side", type=str, required=True, choices=["buy", "sell"], help="交易方向：buy 或 sell")
    p_rec.add_argument("--symbol", type=str, required=True, help="股票代码，如 600487.SH 或 600487")
    p_rec.add_argument("--price", type=float, required=True, help="成交均价（元）")
    p_rec.add_argument("--shares", type=int, required=True, help="成交股数（正整数，如 100）")
    p_rec.add_argument("--name", type=str, default="", help="可选股票中文名称")
    p_rec.add_argument("--industry", type=str, default="", help="可选所属行业/主线")
    p_rec.add_argument("--note", type=str, default="", help="成交理由、止损位或处置定性备注")
    p_rec.add_argument("--trade-date", type=str, default="", help="成交日期 YYYY-MM-DD（默认今日）")
    p_rec.add_argument("--portfolio-path", type=str, default="", help="可选覆盖 portfolio.md 路径")
    p_rec.add_argument("--trade-log-path", type=str, default="", help="可选覆盖 trade_log.md 路径")
    p_rec.add_argument("--allow-negative-cash", action="store_true", help="允许可用现金记为负值（仅补账用）")

    args = parser.parse_args()

    cfg = settings
    updates: Dict[str, Any] = {}
    if getattr(args, "portfolio_path", "").strip():
        updates["portfolio_md_path"] = Path(args.portfolio_path.strip())
    if getattr(args, "trade_log_path", "").strip():
        updates["trade_log_md_path"] = Path(args.trade_log_path.strip())
    if updates:
        cfg = settings.model_copy(update=updates)

    if args.command == "status":
        res = get_portfolio_overview(settings=cfg, refresh_quotes=args.refresh_quotes)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "record":
        res = record_trade(
            side=args.side,
            symbol=args.symbol,
            price=args.price,
            shares=args.shares,
            name=args.name,
            industry=args.industry,
            note=args.note,
            trade_date=args.trade_date.strip() or None,
            settings=cfg,
            allow_negative_cash=args.allow_negative_cash,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
