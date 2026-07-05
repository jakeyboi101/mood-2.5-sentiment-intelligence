"""Mood v4 frontend/backend report contract, based on Mood Web App v3.1.

This module converts the raw Mood engine output into a stable, frontend-friendly
report object so the UI never has to guess which dataframe/field exists.
"""

from __future__ import annotations

import math
import os
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from . import mood_engine as mood

DEFAULT_WATCHLIST = ["AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "META", "GOOGL", "NFLX"]

TICKER_META: Dict[str, Dict[str, str]] = {
    "AAPL": {"company": "Apple Inc.", "exchange": "NASDAQ", "sector": "Technology", "logo": ""},
    "MSFT": {"company": "Microsoft", "exchange": "NASDAQ", "sector": "Software", "logo": "▦"},
    "AMZN": {"company": "Amazon.com", "exchange": "NASDAQ", "sector": "Consumer / Cloud", "logo": "a"},
    "NVDA": {"company": "NVIDIA", "exchange": "NASDAQ", "sector": "Semiconductors", "logo": "◆"},
    "TSLA": {"company": "Tesla", "exchange": "NASDAQ", "sector": "Automotive", "logo": "T"},
    "META": {"company": "Meta Platforms", "exchange": "NASDAQ", "sector": "Social Media", "logo": "∞"},
    "GOOGL": {"company": "Alphabet", "exchange": "NASDAQ", "sector": "Internet", "logo": "G"},
    "GOOG": {"company": "Alphabet", "exchange": "NASDAQ", "sector": "Internet", "logo": "G"},
    "NFLX": {"company": "Netflix", "exchange": "NASDAQ", "sector": "Entertainment", "logo": "N"},
    "AMD": {"company": "Advanced Micro Devices", "exchange": "NASDAQ", "sector": "Semiconductors", "logo": "A"},
    "PLTR": {"company": "Palantir", "exchange": "NASDAQ", "sector": "Software / AI", "logo": "P"},
    "INTC": {"company": "Intel", "exchange": "NASDAQ", "sector": "Semiconductors", "logo": "I"},
}

COMPANY_TO_TICKER = {
    "APPLE": "AAPL",
    "APPLE INC": "AAPL",
    "MICROSOFT": "MSFT",
    "AMAZON": "AMZN",
    "AMAZON.COM": "AMZN",
    "NVIDIA": "NVDA",
    "TESLA": "TSLA",
    "META": "META",
    "FACEBOOK": "META",
    "ALPHABET": "GOOGL",
    "GOOGLE": "GOOGL",
    "NETFLIX": "NFLX",
    "PALANTIR": "PLTR",
    "ADVANCED MICRO DEVICES": "AMD",
    "INTEL": "INTC",
}

FALLBACK_SCORES = {"AAPL": 67, "MSFT": 72, "AMZN": 58, "NVDA": 81, "TSLA": 46, "META": 60, "GOOGL": 63, "NFLX": 54}

DISCLAIMER = (
    "Mood Score reflects public sentiment from available public data. It is not financial advice, "
    "not a personalized recommendation, and should be used for research only."
)


def resolve_user_stock(user_input: str) -> Dict[str, str]:
    """Resolve a ticker-like input or common company name into UI metadata."""
    raw = (user_input or "AAPL").strip()
    normalized = raw.upper().replace(".", "").replace(",", "")
    ticker = COMPANY_TO_TICKER.get(normalized, normalized)
    try:
        ticker = mood.resolve_ticker(ticker)
    except Exception:
        ticker = ticker[:12].upper() or "AAPL"
    meta = TICKER_META.get(ticker, {})
    company = meta.get("company") or mood.TICKER_COMPANIES.get(ticker) or raw.title() or ticker
    return {
        "ticker": ticker,
        "company": company,
        "exchange": meta.get("exchange", "Public Markets"),
        "sector": meta.get("sector", "Public Markets"),
        "logo": meta.get("logo", ticker[:1]),
    }


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None:
            return default
        if isinstance(value, float) and math.isnan(value):
            return default
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        f = safe_float(value, None)
        return int(round(f)) if f is not None else default
    except Exception:
        return default


def safe_df(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy()
    return pd.DataFrame()


def score_color(score: Any) -> str:
    score = safe_float(score, 50.0) or 50.0
    if score >= 65:
        return "#16a34a"
    if score >= 55:
        return "#65a30d"
    if score > 45:
        return "#f59e0b"
    return "#ef4444"


def normalized_label(score: Any, no_signal: bool = False) -> str:
    score = safe_float(score, 50.0) or 50.0
    if no_signal:
        return "No Clear Signal"
    if score >= 80:
        return "Very Bullish"
    if score >= 65:
        return "Moderately Bullish"
    if score >= 55:
        return "Slightly Bullish"
    if score > 45:
        return "Mixed / Neutral"
    if score > 35:
        return "Slightly Bearish"
    return "Bearish"


def one_liner(ticker: str, score: Any, no_signal: bool = False) -> str:
    score = safe_float(score, 50.0) or 50.0
    if no_signal:
        return f"Mood does not detect a clear public sentiment signal for {ticker} yet."
    if score >= 80:
        return f"People are demonstrating a strongly positive attitude toward {ticker}."
    if score >= 65:
        return f"People are demonstrating a somewhat positive attitude toward {ticker}."
    if score >= 55:
        return f"Public sentiment is leaning slightly positive toward {ticker}."
    if score > 45:
        return f"Public sentiment toward {ticker} is mixed or neutral right now."
    if score > 35:
        return f"Public sentiment is leaning somewhat cautious toward {ticker}."
    return f"People are demonstrating a negative attitude toward {ticker} in this window."


def source_features(summary: Dict[str, Any], source: str) -> Dict[str, Any]:
    return ((summary.get("source_features") or {}).get(source) or {}) if isinstance(summary, dict) else {}


def source_count(summary: Dict[str, Any], source: str) -> int:
    sf = source_features(summary, source)
    return safe_int(sf.get("item_count", sf.get("article_count", 0)), 0)


def source_score(summary: Dict[str, Any], source: str) -> Optional[float]:
    sf = source_features(summary, source)
    return safe_float(sf.get("mood_score"), None)


def aggregate_breakdown(summary: Dict[str, Any]) -> Dict[str, float]:
    """Weighted positive/negative/neutral ratios across available sources."""
    rows = []
    for src in ["news", "social"]:
        sf = source_features(summary, src)
        count = source_count(summary, src)
        if count <= 0:
            continue
        rows.append((
            count,
            safe_float(sf.get("positive_ratio"), 0.0) or 0.0,
            safe_float(sf.get("negative_ratio"), 0.0) or 0.0,
            safe_float(sf.get("neutral_ratio"), 0.0) or 0.0,
        ))
    if not rows:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
    total = sum(r[0] for r in rows) or 1
    pos = sum(c * p for c, p, _, _ in rows) / total
    neg = sum(c * n for c, _, n, _ in rows) / total
    neu = max(0.0, 1.0 - pos - neg)
    return {"positive": pos, "negative": neg, "neutral": neu}


def _record_from_row(row: pd.Series, positive: bool, source_label: str) -> Dict[str, Any]:
    title = row.get("title") or row.get("text") or row.get("description") or "Untitled public sentiment item"
    text = row.get("text") or row.get("description") or row.get("content") or title
    source = row.get("source") or row.get("platform") or row.get("author") or source_label
    url = row.get("url") or ""
    raw_date = row.get("publishedAt") or row.get("created_at") or row.get("date") or ""
    try:
        date = pd.to_datetime(raw_date).strftime("%b %d, %Y") if raw_date else ""
    except Exception:
        date = ""
    return {
        "title": str(title),
        "text": str(text),
        "source": str(source),
        "date": date,
        "url": str(url),
        "sentiment_score": safe_float(row.get("sentiment_score"), None),
        "relevance_score": safe_float(row.get("relevance_score"), None),
        "kind": source_label,
        "polarity": "positive" if positive else "negative",
    }


def evidence_list(output: Dict[str, Any], positive: bool = True, limit: int = 5) -> List[Dict[str, Any]]:
    keys = [
        ("top_positive_news" if positive else "top_negative_news", "News"),
        ("top_positive_social" if positive else "top_negative_social", "Social"),
    ]
    records: List[Dict[str, Any]] = []
    for key, label in keys:
        df = safe_df(output.get(key))
        if df.empty:
            continue
        for _, row in df.head(limit).iterrows():
            records.append(_record_from_row(row, positive=positive, source_label=label))
    def sorter(item: Dict[str, Any]) -> float:
        val = item.get("sentiment_score")
        if val is None:
            return 0.0
        return abs(float(val))
    records.sort(key=sorter, reverse=True)
    return records[:limit]


def daily_mood_trend(output: Dict[str, Any]) -> pd.DataFrame:
    """Return daily trend dataframe with date, news_score, social_score, mood_score, item_count."""
    frames = []
    for src, key in [("news", "daily_news_df"), ("social", "daily_social_df")]:
        df = safe_df(output.get(key))
        if df.empty or "date" not in df.columns:
            continue
        temp = df.copy()
        temp["date"] = pd.to_datetime(temp["date"], errors="coerce")
        temp = temp.dropna(subset=["date"])
        if temp.empty:
            continue
        temp["item_count"] = temp.get("item_count", temp.get("article_count", temp.get("post_count", 0)))
        temp[f"{src}_score"] = 50 + (temp.get("avg_sentiment", 0).astype(float) * 25)
        temp[f"{src}_score"] = temp[f"{src}_score"].clip(0, 100)
        frames.append(temp[["date", "item_count", f"{src}_score"]])
    if not frames:
        return pd.DataFrame(columns=["date", "mood_score", "news_score", "social_score", "item_count"])
    base = None
    for frame in frames:
        base = frame if base is None else pd.merge(base, frame, on="date", how="outer", suffixes=("", "_dup"))
    base = base.sort_values("date").reset_index(drop=True)
    item_cols = [c for c in base.columns if c.startswith("item_count")]
    base["item_count"] = base[item_cols].fillna(0).sum(axis=1) if item_cols else 0
    for col in ["news_score", "social_score"]:
        if col not in base.columns:
            base[col] = pd.NA
    base["mood_score"] = base[["news_score", "social_score"]].mean(axis=1, skipna=True)
    return base[["date", "mood_score", "news_score", "social_score", "item_count"]]


def normalize_report_output(output: Optional[Dict[str, Any]], user_input: str = "AAPL", error: Optional[str] = None) -> Dict[str, Any]:
    """Convert raw engine output into a stable frontend contract."""
    meta = resolve_user_stock(user_input)
    output = output or {}
    summary = output.get("summary", {}) if isinstance(output, dict) else {}
    ticker = str(summary.get("ticker") or meta["ticker"]).upper()
    meta = {**resolve_user_stock(ticker), **{k: v for k, v in meta.items() if v}}
    score = safe_float(summary.get("mood_score"), FALLBACK_SCORES.get(ticker, 50)) or 50.0
    no_signal = bool(summary.get("no_signal", False)) or bool(error)
    label = normalized_label(score, no_signal=no_signal)
    breakdown = aggregate_breakdown(summary)
    trend = daily_mood_trend(output)
    top_positive = evidence_list(output, positive=True, limit=5)
    top_negative = evidence_list(output, positive=False, limit=5)
    news_count = source_count(summary, "news")
    social_count = source_count(summary, "social")
    generated = summary.get("generated_at_utc") or datetime.now(timezone.utc).isoformat()
    explanation = summary.get("plain_english_explanation") or one_liner(ticker, score, no_signal=no_signal)
    if error:
        explanation = f"Mood could not generate a fresh report because: {error}. Try demo mode, clear cache, or reduce API usage."
    return {
        "ok": error is None,
        "error": error,
        "ticker": ticker,
        "company": meta.get("company") or summary.get("company") or ticker,
        "exchange": meta.get("exchange", "Public Markets"),
        "sector": meta.get("sector", "Public Markets"),
        "logo": meta.get("logo", ticker[:1]),
        "time_window_days": safe_int(summary.get("time_window_days"), 7),
        "generated_at_utc": generated,
        "mood_score": score,
        "score_color": score_color(score),
        "sentiment_label": label,
        "sentiment_signal": summary.get("sentiment_signal") or label,
        "recommendation_style": summary.get("sentiment_based_recommendation") or "SENTIMENT RESEARCH SIGNAL",
        "confidence_label": summary.get("confidence_label", "Low" if no_signal else "Medium"),
        "evidence_quality_label": summary.get("evidence_quality_label", "Poor" if no_signal else "Fair"),
        "source_agreement": summary.get("source_agreement", "Not enough source data"),
        "no_signal": no_signal,
        "no_signal_reasons": summary.get("no_signal_reasons", []) or ([error] if error else []),
        "one_liner": one_liner(ticker, score, no_signal=no_signal),
        "plain_english_explanation": explanation,
        "breakdown": breakdown,
        "source_counts": {"news": news_count, "social": social_count, "total": news_count + social_count},
        "source_scores": {"news": source_score(summary, "news"), "social": source_score(summary, "social")},
        "trend_df": trend,
        "top_positive": top_positive,
        "top_negative": top_negative,
        "disclaimer": summary.get("disclaimer", DISCLAIMER),
        "raw_output": output,
        "loaded_from_cache": bool(output.get("loaded_from_cache", False)) if isinstance(output, dict) else False,
    }


def fallback_watchlist_report(ticker: str) -> Dict[str, Any]:
    meta = resolve_user_stock(ticker)
    score = FALLBACK_SCORES.get(meta["ticker"], 55)
    fake_output = {
        "summary": {
            "ticker": meta["ticker"],
            "company": meta["company"],
            "time_window_days": 7,
            "mood_score": score,
            "confidence_label": "Demo",
            "evidence_quality_label": "Demo",
            "no_signal": False,
            "source_features": {},
            "plain_english_explanation": one_liner(meta["ticker"], score),
        }
    }
    return normalize_report_output(fake_output, user_input=ticker)
