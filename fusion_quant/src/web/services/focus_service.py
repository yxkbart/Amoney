"""每日 3 分钟聚焦行动台（Daily Focus Plan）看板领域子服务。"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from src.ai_agent.bridge import DEFAULT_IMPORT_DECISIONS_NAME
from src.ai_agent.focus_planner import (
    DAILY_FOCUS_PLAN_FILENAME,
    DEFAULT_MAX_FOCUS_PICKS,
    build_daily_focus_plan,
    build_focus_ai_review_pack,
    load_daily_focus_plan,
)

from .context import ServiceContext

logger = logging.getLogger(__name__)


class FocusService:
    """负责读取、实时兜底与刷新 data_store/daily_focus_plan.json，严格只读实盘账本。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def get_focus_plan(
        self,
        *,
        as_of_date: str | None = None,
        auto_build: bool = True,
        max_picks: int = DEFAULT_MAX_FOCUS_PICKS,
    ) -> Dict[str, Any]:
        """
        读取已落盘的每日聚焦行动台；
        若尚未落盘、或传入了不同日期、或最新实盘账本状态变化，则在 auto_build=True 时基于本地四池实时生成兜底计划。
        """
        cfg = self.ctx.settings
        target_dt = (as_of_date or "").strip()[:10] or None
        cached = load_daily_focus_plan(cfg)

        if cached and cached.get("plan_date"):
            cached_dt = str(cached.get("plan_date") or "")[:10]
            top_data = self.ctx.load_top_candidates_file()
            burst_data = (
                self.ctx.load_burst_candidates_file() if cfg.enable_burst_swing_track else {}
            )
            latest_top_dt = str(top_data.get("as_of_date") or top_data.get("market_latest_date") or "")[:10]
            latest_burst_dt = str(burst_data.get("as_of_date") or burst_data.get("market_latest_date") or "")[:10]
            latest_pool_dt = max(latest_top_dt, latest_burst_dt)
            cached_stats = cached.get("pool_funnel_stats") or {}
            cached_burst_cnt = int(cached_stats.get("burst_pool_count") or 0)
            burst_cands_exist = bool(burst_data.get("candidates"))
            burst_needs_merge = bool(cfg.enable_burst_swing_track and burst_cands_exist and cached_burst_cnt == 0)
            # 若旧版缓存尚未纳入六池（缺 hot_list_pool_count），自动升级重算一次
            legacy_needs_upgrade = "hot_list_pool_count" not in cached_stats
            # 若请求特定历史日与缓存一致，或未指定日期且缓存不旧于最新双池日期且未缺失新生成的爆发池，直接返回
            if not burst_needs_merge and not legacy_needs_upgrade and (
                (target_dt and cached_dt == target_dt)
                or (not target_dt and (not latest_pool_dt or cached_dt >= latest_pool_dt))
            ):
                from src.ai_agent.focus_planner import load_account_mode_snapshot

                live_account = load_account_mode_snapshot(cfg)
                if live_account.account_mode == (cached.get("account_snapshot") or {}).get("account_mode"):
                    cached["account_snapshot"] = live_account.model_dump()
                    return {
                        "exists": True,
                        "file": DAILY_FOCUS_PLAN_FILENAME,
                        "plan": cached,
                    }

        if not auto_build:
            return {
                "exists": False,
                "file": DAILY_FOCUS_PLAN_FILENAME,
                "plan": None,
            }

        plan = self.refresh_focus_plan(as_of_date=target_dt, max_picks=max_picks, save_to_disk=True)
        return {
            "exists": True,
            "file": DAILY_FOCUS_PLAN_FILENAME,
            "plan": plan,
        }

    def refresh_focus_plan(
        self,
        *,
        as_of_date: str | None = None,
        max_picks: int = DEFAULT_MAX_FOCUS_PICKS,
        save_to_disk: bool = True,
    ) -> Dict[str, Any]:
        """基于本地五大候选池（V2+短线爆发+自选+主线+打板）、最新 AI 决策与只读实盘账本重新生成每日聚焦行动台。"""
        cfg = self.ctx.settings
        top_data = self.ctx.load_top_candidates_file()
        v2_cands = list(top_data.get("candidates") or [])
        burst_data = self.ctx.load_burst_candidates_file() if cfg.enable_burst_swing_track else {}
        burst_cands = list(burst_data.get("candidates") or [])
        eff_dt = (as_of_date or "").strip()[:10] or str(
            top_data.get("as_of_date")
            or top_data.get("market_latest_date")
            or burst_data.get("as_of_date")
            or burst_data.get("market_latest_date")
            or ""
        )[:10] or None

        # 检测同日是否已有非 Mock 真实 AI 决策以设置清晰来源标签
        source = "rule_auto"
        model_name = "rule-focus-planner-v1"
        external_focus_override: Dict[str, Any] | None = None
        if eff_dt:
            recs = self.ctx.rec_repo.list_recommendations(as_of_date=eff_dt, include_mock=False)
            if recs:
                m_name = str(recs[0].get("model_name") or "")
                source = "antigravity_bridge" if "antigravity" in m_name.lower() else "llm_auto"
                model_name = m_name or source
                # 若同日已完成 AI 定榜导入，刷新时同步保留 antigravity_decisions.json 中的顶层 focus_plan 覆盖包
                external_focus_override = self._load_matching_ai_focus_override(eff_dt, source=source)

        plan = build_daily_focus_plan(
            settings=cfg,
            as_of_date=eff_dt,
            v2_candidates=v2_cands if v2_cands else None,
            burst_candidates=burst_cands if burst_cands else None,
            repository=self.ctx.rec_repo,
            app_sqlite=self.ctx.app_sqlite,
            external_focus_override=external_focus_override,
            source=source,
            model_name=model_name,
            max_picks=max_picks,
            save_to_disk=save_to_disk,
        )
        return plan.model_dump()

    def _load_matching_ai_focus_override(
        self,
        eff_dt: str | None,
        *,
        source: str,
    ) -> Dict[str, Any] | None:
        """读取同日已导入的 AI 定榜 focus_plan 覆盖包，避免刷新行动台时退回默认模板。"""
        if source not in ("antigravity_bridge", "llm_auto"):
            return None
        decisions_path = self.ctx.settings.data_store_dir / DEFAULT_IMPORT_DECISIONS_NAME
        if not decisions_path.exists():
            return None
        try:
            raw_input = json.loads(decisions_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("读取 %s 以保留 AI 定榜覆盖失败（忽略降级）: %s", decisions_path.name, exc)
            return None
        if not isinstance(raw_input, dict):
            return None
        raw_focus_plan = raw_input.get("focus_plan")
        if not isinstance(raw_focus_plan, dict):
            return None
        has_content = bool(
            str(raw_focus_plan.get("macro_brief") or "").strip()
            or raw_focus_plan.get("picks")
            or raw_focus_plan.get("focus_picks")
        )
        if not has_content:
            return None
        file_dt = str(raw_input.get("as_of_date") or "").strip()[:10]
        if eff_dt and file_dt and file_dt != eff_dt:
            return None
        return raw_focus_plan

    def export_ai_review_pack(
        self,
        *,
        as_of_date: str | None = None,
        max_attack_candidates: int = 15,
    ) -> Dict[str, Any]:
        """导出六池高纯度精筛终审包（Top 15 进攻 + 全部自选）与 Antigravity 终审提示词。"""
        cfg = self.ctx.settings
        res = build_focus_ai_review_pack(
            settings=cfg,
            as_of_date=as_of_date,
            repository=self.ctx.rec_repo,
            app_sqlite=self.ctx.app_sqlite,
            max_attack_candidates=max_attack_candidates,
            save_to_disk=True,
        )
        res["llm_configured"] = bool(cfg.llm_api_key.strip())
        return res

    def get_focus_plan_summary(self) -> Dict[str, Any]:
        """返回供 /api/overview 展示的精简每日聚焦摘要（不触发重算）。"""
        cached = load_daily_focus_plan(self.ctx.settings)
        if not cached or not cached.get("plan_date"):
            return {
                "exists": False,
                "plan_date": None,
                "source": None,
                "account_mode": "empty_cash",
                "focus_count": 0,
                "eliminated_count": 0,
                "primary_symbol": None,
                "primary_name": None,
            }
        picks = cached.get("focus_picks") or []
        first = picks[0] if picks and isinstance(picks[0], dict) else {}
        return {
            "exists": True,
            "plan_date": cached.get("plan_date"),
            "generated_at": cached.get("generated_at"),
            "source": cached.get("source"),
            "account_mode": (cached.get("account_snapshot") or {}).get("account_mode", "empty_cash"),
            "focus_count": len(picks),
            "eliminated_count": len(cached.get("eliminated_warnings") or []),
            "primary_symbol": first.get("symbol"),
            "primary_name": first.get("name"),
        }
