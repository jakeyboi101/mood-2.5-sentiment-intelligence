
"""Mood v4.2.11 clean backend API.

This module exposes the stable backend functions that any frontend can call.
It combines the Mood v2.5 multi-source sentiment engine with the v3.1 report adapter.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from . import mood_engine as mood
from . import report_adapter as adapter

DEFAULT_WATCHLIST = adapter.DEFAULT_WATCHLIST


def get_mood_report(
    stock: str = "AAPL",
    days_back: int = 7,
    include_news: bool = False,
    include_social: bool = True,
    news_page_size: int = 50,
    social_max_results: int = 50,
    social_provider: str = "demo",
    min_news_relevance_score: float = 5.0,
    min_social_relevance_score: float = 4.0,
    min_total_items: int = 5,
    min_active_sources: int = 1,
    top_n: int = 5,
    allow_partial_sources: bool = True,
    use_cache: bool = True,
    cache_max_age_hours: float = 6,
    save_outputs: bool = True,
    show_raw_engine_output: bool = False,
) -> Dict[str, Any]:
    """Return one clean, frontend-ready Mood report dictionary.

    The function can still run in demo/social mode, but the notebook Run-All path
    now runs the live NewsAPI test automatically after loading NEWS_API_KEY from Secrets.
    """
    try:
        # Refresh API keys at call time so NewsAPI works even if a key was added after import.
        if hasattr(mood, "sync_runtime_api_keys"):
            mood.sync_runtime_api_keys()
        raw_output = mood.run_multisource_mood_score(
            stock=stock,
            days_back=int(days_back),
            include_news=bool(include_news),
            include_social=bool(include_social),
            news_page_size=int(news_page_size),
            social_max_results=int(social_max_results),
            social_provider=social_provider,
            min_news_relevance_score=float(min_news_relevance_score),
            min_social_relevance_score=float(min_social_relevance_score),
            min_total_items=int(min_total_items),
            min_active_sources=int(min_active_sources),
            top_n=int(top_n),
            allow_partial_sources=bool(allow_partial_sources),
            use_cache=bool(use_cache),
            cache_max_age_hours=float(cache_max_age_hours),
            save_outputs=bool(save_outputs),
            show_dashboard=False,
            show_charts=False,
        )
        report = adapter.normalize_report_output(raw_output, user_input=stock)
    except Exception as exc:
        report = adapter.normalize_report_output(None, user_input=stock, error=str(exc))
    if not show_raw_engine_output:
        report.pop("raw_output", None)
    return report


def get_watchlist_reports(
    watchlist: Optional[Iterable[str]] = None,
    days_back: int = 7,
    generate: bool = False,
    include_news: bool = False,
    include_social: bool = True,
    social_provider: str = "demo",
    min_total_items: int = 5,
    use_cache: bool = True,
    cache_max_age_hours: float = 6,
) -> List[Dict[str, Any]]:
    """Return homepage/watchlist-ready reports.

    generate=False returns instant fallback/demo cards without API calls.
    generate=True runs the Mood engine for each ticker using the provided source settings.
    """
    tickers = list(watchlist or DEFAULT_WATCHLIST)
    reports = []
    for stock in tickers:
        if generate:
            report = get_mood_report(
                stock=stock,
                days_back=days_back,
                include_news=include_news,
                include_social=include_social,
                social_provider=social_provider,
                min_total_items=min_total_items,
                use_cache=use_cache,
                cache_max_age_hours=cache_max_age_hours,
                save_outputs=True,
                show_raw_engine_output=False,
            )
        else:
            report = adapter.fallback_watchlist_report(stock)
            report.pop("raw_output", None)
        reports.append(report)
    return reports


def validate_mood_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Validate that the report contains the fields the frontend requires."""
    required = [
        "ok", "ticker", "company", "exchange", "sector", "logo", "time_window_days",
        "mood_score", "score_color", "sentiment_label", "confidence_label",
        "evidence_quality_label", "source_agreement", "no_signal", "one_liner",
        "plain_english_explanation", "breakdown", "source_counts", "source_scores",
        "top_positive", "top_negative", "disclaimer"
    ]
    missing = [key for key in required if key not in report]
    trend_ok = "trend_df" in report and isinstance(report["trend_df"], pd.DataFrame)
    evidence_ok = isinstance(report.get("top_positive"), list) and isinstance(report.get("top_negative"), list)
    return {
        "valid": not missing and trend_ok and evidence_ok,
        "missing_fields": missing,
        "trend_is_dataframe": trend_ok,
        "evidence_lists_ok": evidence_ok,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def frontend_json(report: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a report into JSON-serializable data for React/Next.js/v0."""
    clean = dict(report)
    trend_df = clean.pop("trend_df", pd.DataFrame())
    if isinstance(trend_df, pd.DataFrame):
        trend = trend_df.copy()
        if "date" in trend.columns:
            trend["date"] = pd.to_datetime(trend["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        clean["trend"] = trend.where(pd.notna(trend), None).to_dict(orient="records")
    else:
        clean["trend"] = []
    # Ensure JSON-serializable primitives.
    return json.loads(json.dumps(clean, default=str))


def save_frontend_json(report: Dict[str, Any], path: str = "mood_v4_sample_report.json") -> str:
    data = frontend_json(report)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path
