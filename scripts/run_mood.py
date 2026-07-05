"""Run Mood from the command line.

Examples:
    python scripts/run_mood.py --ticker AMZN --days-back 7 --news-page-size 25
    python scripts/run_mood.py --ticker AMZN --no-news
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running the script from the repository root without installing the package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from mood import mood_v4_api


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Mood report for a stock ticker.")
    parser.add_argument("--ticker", default="AMZN", help="Ticker symbol, e.g. AMZN, AAPL, MSFT.")
    parser.add_argument("--days-back", type=int, default=7, help="News lookback window in days.")
    parser.add_argument("--news-page-size", type=int, default=25, help="Max NewsAPI articles to request.")
    parser.add_argument("--min-news-relevance-score", type=float, default=5.0)
    parser.add_argument("--include-social", action="store_true", help="Include demo social posts.")
    parser.add_argument("--no-news", action="store_true", help="Run without live NewsAPI news.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for JSON output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if load_dotenv:
        load_dotenv(REPO_ROOT / ".env")

    output_dir = REPO_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    include_news = not args.no_news
    if include_news and not os.getenv("NEWS_API_KEY"):
        print("NEWS_API_KEY is not set. Run with --no-news or create a .env file from .env.example.")
        raise SystemExit(1)

    report = mood_v4_api.get_mood_report(
        stock=args.ticker.upper(),
        days_back=args.days_back,
        include_news=include_news,
        include_social=args.include_social,
        social_provider="demo",
        news_page_size=args.news_page_size,
        min_news_relevance_score=args.min_news_relevance_score,
        min_total_items=3,
        use_cache=False,
        save_outputs=False,
        show_raw_engine_output=False,
    )

    out_path = output_dir / f"{args.ticker.upper()}_mood_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print(f"Saved Mood report: {out_path}")
    print(f"Ticker: {report.get('ticker')}")
    print(f"Mood score: {report.get('mood_score')}")
    print(f"Sentiment label: {report.get('sentiment_label') or report.get('mood_label') or report.get('label')}")


if __name__ == "__main__":
    main()
