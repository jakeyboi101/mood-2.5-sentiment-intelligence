"""Mood v4.2.13 backend engine with finance-specific article sentiment ensemble and stricter relevance filtering.

Core multi-source sentiment functions plus NewsAPI dedupe, relevance/noise filtering, and DistilRoBERTa + Prosus FinBERT article scoring.
API keys are read from os.environ["NEWS_API_KEY"], which the notebook loads from Colab Secrets before import.
"""


import os
import re
import json
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit, urlunsplit

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

try:
    nltk.download("vader_lexicon", quiet=True)
except Exception:
    pass

# Project paths. Streamlit can override MOOD_PROJECT_DIR via environment variable.
PROJECT_DIR = os.environ.get("MOOD_PROJECT_DIR", os.path.join(os.getcwd(), "Stock_Sentiment_Project"))
ARTIFACT_DIR = os.path.join(PROJECT_DIR, "artifacts")
MOOD_SCORE_ARTIFACT_DIR = os.path.join(ARTIFACT_DIR, "mood_score_reports")
MULTISOURCE_ARTIFACT_DIR = os.path.join(ARTIFACT_DIR, "mood_multisource_reports")
os.makedirs(MOOD_SCORE_ARTIFACT_DIR, exist_ok=True)
os.makedirs(MULTISOURCE_ARTIFACT_DIR, exist_ok=True)

# API keys are optional. The frontend/app or notebook can assign these globals at runtime.
NEWS_API_KEY = os.environ.get("NEWS_API_KEY")
X_BEARER_TOKEN = os.environ.get("X_BEARER_TOKEN") or os.environ.get("TWITTER_BEARER_TOKEN")


def sync_runtime_api_keys(news_api_key=None, x_bearer_token=None, verbose=False):
    """Refresh module-level API keys from explicit args or environment variables.

    The notebook loads NEWS_API_KEY from Colab Secrets into os.environ before import.
    This function simply syncs that environment value into the module globals.
    """
    global NEWS_API_KEY, X_BEARER_TOKEN

    if news_api_key and str(news_api_key).strip():
        os.environ["NEWS_API_KEY"] = str(news_api_key).strip()
    if x_bearer_token and str(x_bearer_token).strip():
        os.environ["X_BEARER_TOKEN"] = str(x_bearer_token).strip()

    NEWS_API_KEY = os.environ.get("NEWS_API_KEY") or NEWS_API_KEY
    X_BEARER_TOKEN = os.environ.get("X_BEARER_TOKEN") or os.environ.get("TWITTER_BEARER_TOKEN") or X_BEARER_TOKEN

    status = {"NEWS_API_KEY": bool(NEWS_API_KEY), "X_BEARER_TOKEN": bool(X_BEARER_TOKEN)}
    if verbose:
        print("Runtime API key status:", status)
    return status


TICKER_COMPANIES = {
    "AAPL": "Apple",
    "AMZN": "Amazon",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "GOOG": "Google",
    "META": "Meta",
    "TSLA": "Tesla",
    "NFLX": "Netflix",
    "INTC": "Intel",
    "NVDA": "Nvidia",
    "AMD": "Advanced Micro Devices",
    "BA": "Boeing",
    "ENPH": "Enphase Energy",
    "ZS": "Zscaler",
}

TICKER_ALIASES = {
    "AAPL": ["Apple", "Apple Inc", "Apple stock", "iPhone", "Mac", "iPad"],
    "AMZN": ["Amazon", "Amazon.com", "Amazon stock", "AWS", "Amazon Web Services"],
    "MSFT": ["Microsoft", "Microsoft stock", "Azure", "Windows", "LinkedIn"],
    "GOOGL": ["Alphabet", "Google", "Google stock", "YouTube", "Google Cloud"],
    "GOOG": ["Alphabet", "Google", "Google stock", "YouTube", "Google Cloud"],
    "META": ["Meta", "Meta Platforms", "Facebook", "Instagram", "WhatsApp"],
    "TSLA": ["Tesla", "Tesla stock", "Tesla Inc"],
    "NFLX": ["Netflix", "Netflix stock"],
    "INTC": ["Intel", "Intel stock", "Intel Corp", "Intel Corporation"],
    "NVDA": ["Nvidia", "NVIDIA", "Nvidia stock"],
    "AMD": ["AMD", "Advanced Micro Devices", "AMD stock"],
    "BA": ["Boeing", "Boeing stock", "Boeing Co"],
    "ENPH": ["Enphase", "Enphase Energy", "Enphase stock"],
    "ZS": ["Zscaler", "Zscaler stock"],
}

# Terms that make an article financially relevant, not just generally about the company/product.
FINANCE_TERMS = [
    "stock", "stocks", "share", "shares", "share price", "stock price", "price target",
    "earnings", "eps", "revenue", "sales", "profit", "profits", "margin", "guidance",
    "forecast", "outlook", "quarter", "quarterly", "fiscal", "results", "report",
    "investor", "investors", "analyst", "analysts", "rating", "upgrade", "downgrade",
    "buy", "sell", "hold", "bullish", "bearish", "valuation", "market cap",
    "nasdaq", "nyse", "wall street", "premarket", "after-hours", "trading",
    "dividend", "buyback", "merger", "acquisition", "antitrust", "regulator", "sec",
    "lawsuit", "probe", "fine", "tariff", "supply chain", "chip", "chips", "semiconductor",
]

IRRELEVANT_TERMS_BY_TICKER = {
    "AAPL": ["recipe", "orchard", "fruit", "cider", "apples"],
    "AMZN": ["rainforest", "amazon river", "amazon basin", "amazonas"],
    "BA": ["british airways"],
    "META": ["metaphysics", "metadata"],
}


# Mood v4.2 article-audit policy. These terms came from the manual NewsAPI audit.
# The goal is to keep stock-relevant investor/business news while excluding noisy product, coupon,
# legal-ad, and weak passing-mention results before they distort the Mood Score.
NOISY_LEGAL_TERMS = [
    "deadline alert", "investor alert", "shareholder alert", "class action", "securities litigation",
    "law office", "law offices", "law firm", "recognized investor counsel", "encourages investors",
    "lead plaintiff", "investigation reminder", "lawsuit deadline", "rosen", "pomerantz", "levi & korsinsky",
    "bronstein gewirtz", "bragar eagel", "glancy prongay", "faruqi", "kirby mcinerney",
]
MEDIA_RELEASE_NOISE_TERMS = [
    "web-dl",
    "web dl",
    "h264",
    "h.264",
    "h265",
    "h.265",
    "x264",
    "x265",
    "1080p",
    "720p",
    "2160p",
    "uhd",
    "hdrip",
    "webrip",
    "brrip",
    "dvdrip",
    "bluray",
    "repack",
    "s01e",
    "s02e",
    "s03e",
    "s04e",
    "s05e",
    "s06e",
    "s07e",
    "s08e",
    "atmos",
    "playweb",
    "rawr",
    "madsky",
    "fortknox",
    "silentrogue",
    "cinefeel",
    "chortle",
    "ntb",
    "n1h4l",
]

EXCLUDED_SOURCE_PATTERNS = [
    "rlsbb.to",
    "post.rlsbb.to",
]
SHOPPING_DEAL_TERMS = [
    "in-stock", "in stock", "coupon", "promo code", "best deals", "deal of the day", "deals of the day",
    "prime day deal", "amazon deals of the day", "$ off", "free shipping", "discount", "clearance",
    "price drop", "buy now", "best iphone cases", "best macbook cases", "groceries at amazon",
    "on amazon for", "available on amazon", "lowest price ever", "favorite headphones",
    "best qhd deals", "nearly 25 off", "prime members", "for prime members",
]

# v4.2.11: Retail product/deal pages are especially noisy for AMZN because
# Amazon is both a public company and a retail marketplace. These pages are
# not investor sentiment unless they explicitly discuss Amazon stock, Prime Day
# sales impact, AWS, revenue, earnings, analysts, or other market/business context.
AMZN_RETAIL_PRODUCT_NOISE_TERMS = [
    "deals:", "deals ", "deals of the day", "amazon deals of the day", "deal:", "lowest price ever",
    "best qhd deals", "favorite headphones", "airpods", "apple accessories", "samsung monitor",
    "curved monitor", "portable power station", "robotic pool cleaner", "headphones are", "nearly 25 off",
    "almost half off", "save", "coupon", "promo code", "prime members", "for prime members",
]

MATERIAL_BUSINESS_CONTEXT_TERMS = [
    "stock", "stocks", "shares", "share price", "stock price", "earnings", "revenue", "profit",
    "guidance", "analyst", "analysts", "rating", "price target", "wall street", "investor",
    "investors", "trading", "premarket", "after-hours", "aws", "cloud", "artificial intelligence",
    "ai demand", "advertising", "ad revenue", "retail sales", "prime day sales", "quarterly",
    "market share", "antitrust", "regulatory", "lawsuit", "margin", "operating income",
]

CONSENT_OR_COOKIE_PAGE_NOISE_TERMS = [
    "accept all", "iab transparency", "consent framework", "store and or access information",
    "partners including", "consent.yahoo.com", "collectconsent",
]

PASSING_MENTION_TERMS = [
    "magnificent seven", "big tech", "tech giants", "nasdaq today", "market wrap", "stock market today",
]

BROAD_MARKET_LIVE_COVERAGE_TERMS = [
    "stock market today", "stock market rebounds", "market rebounds", "market review", "weekly review",
    "dow rises", "dow falls", "dow jones", "s&p 500", "nasdaq composite", "key indexes",
    "key jobs report", "jobs report", "live updates", "live coverage", "market today", "markets today",
    "ai falters", "stocks in focus", "in focus: weekly review",
]

TSLA_PRODUCT_ROBOT_WEAK_TERMS = [
    "optimus", "robot", "robotaxi", "humanoid", "4d chess",
]

# v4.2.6: context terms used to avoid false positives such as product "upgrades"
# being treated like analyst/stock upgrades, and to avoid passing mentions where
# the target company appears only in an article body snippet.
ANALYST_RATING_CONTEXT_TERMS = [
    "analyst", "analysts", "rating", "ratings", "price target", "pt", "reiterate",
    "reiterates", "initiates", "initiated", "overweight", "underweight",
    "outperform", "underperform", "buy rating", "sell rating", "hold rating",
    "upgrade to", "downgrade to", "upgraded to", "downgraded to",
]
FALSE_FINANCE_PHRASES = [
    "stock up",
    "stocking up",
    "stock up on",
    "in stock",
    "out of stock",
    "back in stock",
    "stocking stuffer",
]

# v4.2.12: Retail/content-shopping contexts that can make "stock" a false finance signal.
# Example: "stock up on Disney merch from Amazon" uses "stock" as inventory/shopping language,
# not as Amazon stock-market sentiment.
FALSE_FINANCE_RETAIL_CONTEXT_TERMS = [
    "buying from amazon",
    "will be buying from amazon",
    "from amazon this weekend",
    "on amazon this weekend",
    "shop amazon",
    "shopping on amazon",
    "amazon finds",
    "amazon must haves",
    "must-have amazon",
    "disney adult",
    "disney adults",
    "merch",
    "merchandise",
    "stock up on",
    "add to cart",
    "cart",
]
PRODUCT_CONTEXT_TERMS = [
    "iphone", "ipad", "macbook", "mac", "watch", "airpods", "vision pro",
    "device", "devices", "model", "models", "feature", "features", "design",
    "launch", "released", "release", "roadmap", "prototype", "leak", "leaks",
    "tipped", "rumor", "rumour", "m6", "m7", "pro", "ultra",
]

WEAK_PRODUCT_SIGNAL_TERMS = [
    "product", "products", "launch", "launches", "launched", "unveils", "unveiled",
    "production", "supplier", "supply chain", "demand", "shipments", "units",
    "roadmap", "leak", "leaks", "tipped", "rumor", "rumour",
]

STRONG_INVESTOR_SIGNAL_TERMS = [
    "shares fall", "shares fell", "shares rise", "shares rose", "stock falls", "stock fell", "stock rises",
    "stock jumps", "stock slumps", "downgrade", "upgrade", "price target", "reiterate buy", "buy rating",
    "sell rating", "earnings beat", "earnings miss", "guidance", "raises guidance", "cuts guidance",
    "revenue beats", "revenue misses", "profit warning", "antitrust", "regulatory probe", "lawsuit",
    "short seller", "short bet", "short bets", "bearish", "bullish", "margin pressure",
]

ARTICLE_SCORER_MODELS = {
    "distilroberta_financial_news": "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
    "prosus_finbert": "ProsusAI/finbert",
}

_ARTICLE_SCORER_CACHE = {}


def normalize_article_text(text):
    """Lowercase text and normalize spacing for phrase matching."""
    text = "" if pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9$:.,\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_url_for_dedupe(url):
    """Normalize URL by removing query strings/fragments so tracking links dedupe correctly."""
    if pd.isna(url):
        return ""
    try:
        parts = urlsplit(str(url).strip())
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))
    except Exception:
        return str(url).strip().lower().split("?")[0].split("#")[0]


def normalize_title_for_dedupe(title):
    """Normalize titles enough to deduplicate syndicated copies."""
    text = normalize_article_text(title)
    text = re.sub(r"\s+-\s+[^-]{2,80}$", "", text)
    text = re.sub(r"\s+\|\s+[^|]{2,80}$", "", text)
    return text.strip()

def normalize_story_text_for_cluster(text):
    """Normalize article text for near-duplicate story clustering.

    This is intentionally more aggressive than exact dedupe. It removes publisher
    suffixes, punctuation, and common filler so syndicated copies of the same
    story do not multiply Mood's evidence count.
    """
    text = normalize_article_text(text)
    text = re.sub(r"\b(the new york times|cnbc|bloomberg|techcrunch|reuters|ap news|associated press)\b", " ", text)
    text = re.sub(r"\b(live coverage|stock market today|the post|appeared first on)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


STORY_CLUSTER_STOPWORDS = set("""
    a an and are as at be by for from has have in into is it its of on or over own
    the this that to with after before today yesterday tomorrow says said report reports
    update updates news new why how what when where their there them they but could may
    might amid about across ahead into more most less than then was were will would
""".split())


def story_signature_from_text(text, ticker=None, company=None, max_tokens=14):
    """Build a compact token signature for general near-duplicate clustering."""
    text = normalize_story_text_for_cluster(text)
    remove = set(STORY_CLUSTER_STOPWORDS)
    if ticker:
        remove.add(str(ticker).lower())
    if company:
        for tok in normalize_article_text(company).split():
            remove.add(tok)
    tokens = []
    for tok in text.split():
        if tok in remove or len(tok) <= 2:
            continue
        tokens.append(tok)
    seen = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
    return " ".join(seen[:max_tokens])


def infer_story_cluster_key(row, ticker, company=None):
    """Infer a story-level cluster key.

    Exact URL/title dedupe removes literal duplicates. This function catches
    syndicated/rewritten copies of the same underlying story, such as several
    outlets repeating a Tesla quarterly deliveries update.
    """
    ticker = str(ticker).upper()
    title = row.get("title", "")
    description = row.get("description", "")
    content = row.get("content", "")
    text = f"{title}. {description}. {content}"
    norm = normalize_story_text_for_cluster(text)

    if ticker == "TSLA":
        title_desc_norm = normalize_story_text_for_cluster(f"{title}. {description}")
        has_vehicle_sales = any(k in norm for k in ["deliveries", "delivery", "vehicle", "vehicles", "car sales", "sales"])
        has_q2_context = any(k in norm for k in ["q2", "quarter", "second quarter", "480 126", "480126"])
        has_tesla_sales_event_context = any(k in norm for k in [
            "sales surge", "sales rose", "sales jump", "sales jumped", "sales recover",
            "deliveries jump", "deliveries climb", "delivery beat", "delivery report",
            "deliveries report", "blowout deliveries", "blowout q2 delivery",
            "blowing past expectations", "wall street estimates", "far exceeding estimates",
            "europe demand", "musk backlash", "vehicle deliveries rise"
        ])

        # v4.2.6: cluster the repeated Tesla delivery/sales coverage as one underlying event.
        # Earlier versions split the same Q2 delivery story into several positive/negative sub-clusters
        # ("Europe recovery", "delivery beat", "shares still tumble"), which still overcounted one news event.
        if has_vehicle_sales and (has_q2_context or has_tesla_sales_event_context):
            return f"{ticker}|q2_vehicle_sales_delivery_update"


    # v4.2.11: exact/near title cluster.
    # NewsAPI often returns the same story from multiple syndicated outlets with identical titles
    # but slightly different descriptions/snippets. Cluster by normalized title before falling back
    # to the full text signature so duplicate headlines do not become separate events.
    title_sig = story_signature_from_text(str(title), ticker=ticker, company=company)
    if title_sig and len(title_sig.split()) >= 5:
        return f"{ticker}|title|{title_sig[:120]}"

    sig = story_signature_from_text(text, ticker=ticker, company=company)
    return f"{ticker}|generic|{sig[:120]}" if sig else f"{ticker}|generic|unknown"


def add_story_cluster_metadata(df, ticker, company=None):
    """Add story_cluster_id, story_cluster_size, story_cluster_weight, and coverage_count.

    Mood distinguishes unique stories from repeated coverage. If five outlets
    publish near-duplicates of the same story, coverage_count=5, but each row
    receives story_cluster_weight=1/5 so the story contributes roughly once to
    the weighted Mood Score.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    out["story_cluster_id"] = out.apply(lambda row: infer_story_cluster_key(row, ticker=ticker, company=company), axis=1)
    cluster_sizes = out["story_cluster_id"].value_counts().to_dict()
    out["story_cluster_size"] = out["story_cluster_id"].map(cluster_sizes).fillna(1).astype(int)
    out["coverage_count"] = out["story_cluster_size"]
    out["story_cluster_weight"] = (1.0 / out["story_cluster_size"].clip(lower=1)).astype(float)
    return out


def contains_any_phrase(text, phrases):
    norm = normalize_article_text(text)
    return [p for p in phrases if phrase_in_text(p, norm)]


def filter_context_sensitive_finance_terms(finance_matches, strong_signal_matches, title_desc_text, raw_text):
    """Remove false investor-signal matches caused by product-update language.

    Example fixed by this rule:
    "Apple's next iPad Pro, MacBook Pro upgrades tipped..."
    should be product/roadmap relevance, not an analyst/stock upgrade signal.
    """
    text_norm = normalize_article_text(title_desc_text)
    full_norm = normalize_article_text(raw_text)

    analyst_context = bool(contains_any_phrase(raw_text, ANALYST_RATING_CONTEXT_TERMS))
    product_context = bool(contains_any_phrase(title_desc_text, PRODUCT_CONTEXT_TERMS))

    filtered_finance = list(finance_matches)
    filtered_strong = list(strong_signal_matches)
    product_false_positive = []

    # Treat upgrade/downgrade as investor signals only if an analyst/rating/stock context exists.
    ambiguous_rating_terms = {"upgrade", "downgrade"}
    if product_context and not analyst_context:
        for term in list(ambiguous_rating_terms):
            if term in filtered_finance:
                filtered_finance = [x for x in filtered_finance if x != term]
                product_false_positive.append(f"product_context_{term}")
            if term in filtered_strong:
                filtered_strong = [x for x in filtered_strong if x != term]
                product_false_positive.append(f"product_context_{term}")

    return filtered_finance, filtered_strong, product_false_positive


def resolve_ticker(query):
    """Resolve a user-entered ticker/company name into a supported ticker."""
    if not query:
        raise ValueError("Please provide a ticker or company name.")

    q_raw = str(query).strip()
    q_upper = q_raw.upper()
    q_norm = normalize_article_text(q_raw)

    if q_upper in TICKER_COMPANIES:
        return q_upper

    for ticker, company in TICKER_COMPANIES.items():
        if q_norm == normalize_article_text(company):
            return ticker
        for alias in TICKER_ALIASES.get(ticker, []):
            if q_norm == normalize_article_text(alias):
                return ticker

    # If not in supported list, allow uppercase ticker-like input.
    if re.fullmatch(r"[A-Z]{1,5}", q_upper):
        if q_upper not in TICKER_COMPANIES:
            TICKER_COMPANIES[q_upper] = q_upper
            TICKER_ALIASES.setdefault(q_upper, [q_upper])
        return q_upper

    raise ValueError(
        f"Could not resolve '{query}' to a ticker. Try a ticker like AAPL, TSLA, NVDA, AMZN, etc."
    )


def get_aliases_for_ticker(ticker, company=None):
    """Return deduplicated company aliases for a ticker."""
    ticker = ticker.upper()
    aliases = list(TICKER_ALIASES.get(ticker, []))
    if company:
        aliases.append(company)
    if ticker in TICKER_COMPANIES:
        aliases.append(TICKER_COMPANIES[ticker])

    seen = set()
    clean_aliases = []
    for alias in aliases:
        key = normalize_article_text(alias)
        if key and key not in seen:
            seen.add(key)
            clean_aliases.append(alias)
    return clean_aliases




def generate_generic_aliases(ticker, company=None):
    """Generate generic stock-search aliases for any ticker, including custom user input."""
    ticker = str(ticker).upper().strip()
    company = company or TICKER_COMPANIES.get(ticker, ticker)
    aliases = [ticker, f"${ticker}", f"{ticker} stock", f"{ticker} shares"]
    if company and company != ticker:
        aliases += [company, f"{company} stock", f"{company} shares"]
    return list(dict.fromkeys([a for a in aliases if a]))


def resolve_stock_identity(query):
    """Resolve any user input into ticker/company/aliases for app and API use."""
    ticker = resolve_ticker(query)
    company = TICKER_COMPANIES.get(ticker, ticker)
    aliases = get_aliases_for_ticker(ticker, company=company)
    aliases = list(dict.fromkeys(aliases + generate_generic_aliases(ticker, company=company)))
    return {
        "ticker": ticker,
        "company": company,
        "aliases": aliases,
    }


def phrase_in_text(phrase, normalized_text):
    """Word-boundary phrase match that handles punctuation-normalized article text."""
    phrase = normalize_article_text(phrase)
    if not phrase:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


def find_ticker_mentions(ticker, raw_text):
    """Detect ticker mentions such as AAPL, $AAPL, NASDAQ:AAPL, or (AAPL)."""
    ticker = ticker.upper()
    raw_text = "" if pd.isna(raw_text) else str(raw_text)
    patterns = [
        rf"\${ticker}\b",
        rf"\b{ticker}\b",
        rf"\bNASDAQ\s*:\s*{ticker}\b",
        rf"\bNYSE\s*:\s*{ticker}\b",
        rf"\({ticker}\)",
    ]
    return [pattern for pattern in patterns if re.search(pattern, raw_text, flags=re.IGNORECASE)]



def classify_article_relevance_v1(row, ticker, company=None):
    """Classify investor relevance without changing the production decision.

    This v1 classifier intentionally uses a small set of semantic feature groups
    and explicit junk guards. Its output is diagnostic-only until shadow-mode
    evaluation shows that it is safe to replace the legacy policy.
    """
    ticker = resolve_ticker(ticker)
    company = company or TICKER_COMPANIES.get(ticker, ticker)

    title = "" if pd.isna(row.get("title", "")) else str(row.get("title", ""))
    description = "" if pd.isna(row.get("description", "")) else str(row.get("description", ""))
    content = "" if pd.isna(row.get("content", "")) else str(row.get("content", ""))
    source = "" if pd.isna(row.get("source", "")) else str(row.get("source", ""))
    url = "" if pd.isna(row.get("url", "")) else str(row.get("url", ""))

    title_norm = normalize_article_text(title)
    focal_norm = normalize_article_text(f"{title}. {description}")
    full_norm = normalize_article_text(f"{title}. {description}. {content}")
    source_url_norm = normalize_article_text(f"{source}. {url}")

    aliases = get_aliases_for_ticker(ticker, company=company)
    title_identity = bool(find_ticker_mentions(ticker, title)) or any(
        phrase_in_text(alias, title_norm) for alias in aliases
    )
    focal_identity = bool(find_ticker_mentions(ticker, focal_norm)) or any(
        phrase_in_text(alias, focal_norm) for alias in aliases
    )
    body_identity = bool(find_ticker_mentions(ticker, full_norm)) or any(
        phrase_in_text(alias, full_norm) for alias in aliases
    )

    def matched(terms, text=full_norm):
        return [term for term in terms if phrase_in_text(term, text)]

    # Hard filters are reserved for content that is structurally not financial news.
    consent_hits = matched(CONSENT_OR_COOKIE_PAGE_NOISE_TERMS)
    media_hits = matched(MEDIA_RELEASE_NOISE_TERMS) + matched(EXCLUDED_SOURCE_PATTERNS, source_url_norm)
    shopping_hits = matched(SHOPPING_DEAL_TERMS, focal_norm)
    if ticker == "AMZN":
        shopping_hits += matched(AMZN_RETAIL_PRODUCT_NOISE_TERMS, focal_norm)

    listicle_hits = matched([
        "things to buy", "what to buy", "will be buying", "best deals",
        "gift guide", "must haves", "add to cart", "shop now", "our picks",
    ], focal_norm)
    download_format_hits = matched([
        "web dl", "webrip", "h264", "h265", "x264", "x265", "bluray",
        "torrent", "download release", "cinefeel", "rlsbb",
    ], normalize_article_text(f"{title}. {source}. {url}"))

    investor_hits = matched([
        "shares", "share price", "stock price", "stock rises", "stock falls",
        "earnings", "revenue", "profit", "margin", "guidance", "cash flow",
        "investor", "wall street", "market cap",
    ])
    earnings_analyst_hits = matched([
        "earnings", "revenue", "guidance", "quarterly results", "beats expectations",
        "misses expectations", "analyst", "price target", "upgrade", "downgrade", "rating",
    ])
    legal_risk_hits = matched([
        "regulator", "regulatory", "antitrust", "lawsuit", "investigation",
        "fine", "court ruling", "sec probe", "ftc", "doj",
    ])
    strategic_hits = matched([
        "aws", "cloud", "ai infrastructure", "artificial intelligence", "data center",
        "satellite", "internet service", "partnership", "acquisition", "expansion",
        "contract", "enterprise", "competitive threat", "market share",
    ])
    product_hits = matched([
        "tablet", "fire hd", "device", "ram", "feature", "software update",
        "product update", "new model", "launch", "leak", "rumor", "specification",
    ], focal_norm)
    comparison_hits = matched([
        "competitor", "competition", "compared with", "compared to", "versus",
        "rival", "market share", "wants in on", "still a buy",
    ], focal_norm)

    flags = []
    if title_identity:
        flags.append("target_in_title")
    elif focal_identity:
        flags.append("target_in_description")
    elif body_identity:
        flags.append("target_only_in_body_or_context")
    else:
        flags.append("no_target_identity")
    for label, hits in [
        ("investor_signals", investor_hits),
        ("earnings_or_analyst_signals", earnings_analyst_hits),
        ("legal_or_regulatory_signals", legal_risk_hits),
        ("strategic_business_signals", strategic_hits),
        ("weak_product_signals", product_hits),
        ("comparison_signals", comparison_hits),
        ("shopping_signals", shopping_hits + listicle_hits),
    ]:
        if hits:
            flags.append(label)

    target_score = 0.0
    if title_identity:
        target_score = 9.0
    elif focal_identity:
        target_score = 7.0
    elif body_identity:
        target_score = 2.5

    materiality_score = 0.0
    materiality_score += min(4.0, 1.25 * len(set(earnings_analyst_hits)))
    materiality_score += min(2.5, 0.75 * len(set(investor_hits)))
    materiality_score += min(2.5, 0.75 * len(set(legal_risk_hits)))
    materiality_score += min(2.0, 0.5 * len(set(strategic_hits)))
    if focal_identity:
        materiality_score += 1.0
    if product_hits and not investor_hits and not earnings_analyst_hits:
        materiality_score = min(materiality_score, 3.5)
    materiality_score = float(np.clip(materiality_score, 0.0, 10.0))

    category = "uncertain_borderline"
    decision = "exclude"
    weight = 0.0
    reason = "Insufficient evidence that this is investor-relevant coverage of the target company."

    if consent_hits:
        category = "consent_or_cookie_page_noise"
        reason = "Consent or cookie-page text is not article content."
    elif media_hits or download_format_hits:
        category = "media_release_or_download_noise"
        reason = "Release/download formatting or source patterns indicate non-financial media content."
    elif (shopping_hits or listicle_hits) and not (earnings_analyst_hits or legal_risk_hits):
        category = "shopping_or_consumer_listicle"
        reason = "The article is consumer shopping, deal, product-listing, or listicle content."
    elif not focal_identity:
        category = "unrelated_or_casual_mention"
        reason = "The target is absent from the headline/description or appears only as background."
    elif comparison_hits and (title_identity or focal_identity):
        category = "competitor_or_industry_comparison"
        decision = "full" if materiality_score >= 7.0 and title_identity else "reduced"
        weight = 1.0 if decision == "full" else 0.5
        reason = "The target is discussed through competition, industry positioning, or an investment comparison."
    elif earnings_analyst_hits and (investor_hits or materiality_score >= 5.0):
        category = "earnings_or_analyst_news"
        decision = "full"
        weight = 1.0
        reason = "Target-focused earnings, financial performance, stock reaction, or analyst evidence is present."
    elif legal_risk_hits:
        category = "regulation_or_legal_risk"
        decision = "full" if materiality_score >= 5.0 else "reduced"
        weight = 1.0 if decision == "full" else 0.5
        reason = "Target-focused regulation or legal risk may affect investors."
    elif investor_hits and materiality_score >= 5.0:
        category = "material_investor_news"
        decision = "full"
        weight = 1.0
        reason = "The target is the subject and the article contains material investor signals."
    elif strategic_hits:
        category = "strategic_business_update"
        decision = "full" if materiality_score >= 7.0 else "reduced"
        weight = 1.0 if decision == "full" else 0.5
        reason = "The article concerns strategy, infrastructure, partnerships, or competitive positioning."
    elif product_hits and not earnings_analyst_hits and materiality_score < 5.0:
        category = "weak_product_update"
        decision = "reduced"
        weight = 0.35
        reason = "The target is central, but the update is product-level with weak financial materiality."
    elif target_score >= 7.0:
        category = "uncertain_borderline"
        decision = "reduced"
        weight = 0.4
        reason = "The target is central, but financial materiality is uncertain."

    current_decision = str(row.get("include_in_score", "")).lower()
    current_normalized = {"yes": "full", "reduced": "reduced", "no": "exclude"}.get(
        current_decision, current_decision
    )
    disagrees = bool(current_normalized and current_normalized != decision)

    return {
        "classifier_target_relevance_score": round(target_score, 2),
        "classifier_financial_materiality_score": round(materiality_score, 2),
        "classifier_article_category": category,
        "classifier_include_decision": decision,
        "classifier_relevance_weight": float(weight),
        "classifier_reason": reason,
        "classifier_diagnostic_flags": ", ".join(flags),
        "classifier_disagrees_with_current": disagrees,
    }


def apply_relevance_classifier_shadow(df, ticker, company=None):
    """Append Relevance Classifier v1 diagnostics without changing legacy fields."""
    if df is None or df.empty:
        return df
    shadow_rows = df.apply(
        lambda row: classify_article_relevance_v1(row, ticker=ticker, company=company),
        axis=1,
        result_type="expand",
    )
    return pd.concat([df.reset_index(drop=True), shadow_rows.reset_index(drop=True)], axis=1)


def calculate_article_relevance(row, ticker, company=None, min_relevance_score=5.0):
    """Score whether an article is actually relevant to the target stock.

    v4.2.13 shadow-classifier patch:
    - Separates title/description focus from body-snippet passing mentions.
    - Downgrades product "upgrade/leak/launch" headlines to weak relevance unless
      explicit stock/analyst/earnings/market evidence exists.
    - Excludes articles where the target alias only appears in the content snippet
      and the title/description is about another company/topic.
    """
    ticker = ticker.upper()

    title = row.get("title", "")
    description = row.get("description", "")
    content = row.get("content", "")
    source = row.get("source", "")
    url = row.get("url", "")

    title_desc_text = f"{title}. {description}"
    raw_text = f"{title}. {description}. {content}. {source}. {url}"
    normalized_text = normalize_article_text(raw_text)
    title_desc_norm = normalize_article_text(title_desc_text)

    ticker_matches_raw = find_ticker_mentions(ticker, raw_text)
    ticker_matches_focal = find_ticker_mentions(ticker, title_desc_text)

    aliases = get_aliases_for_ticker(ticker, company=company)
    alias_matches_raw = [alias for alias in aliases if phrase_in_text(alias, normalized_text)]
    alias_matches_focal = [alias for alias in aliases if phrase_in_text(alias, title_desc_norm)]

    finance_matches = [term for term in FINANCE_TERMS if phrase_in_text(term, normalized_text)]
    strong_signal_matches = [term for term in STRONG_INVESTOR_SIGNAL_TERMS if phrase_in_text(term, normalized_text)]
    finance_matches, strong_signal_matches, product_false_positive_matches = filter_context_sensitive_finance_terms(
        finance_matches, strong_signal_matches, title_desc_text, raw_text
    )

    irrelevant_terms = IRRELEVANT_TERMS_BY_TICKER.get(ticker, [])
    irrelevant_matches = [term for term in irrelevant_terms if phrase_in_text(term, normalized_text)]
    noisy_legal_matches = contains_any_phrase(raw_text, NOISY_LEGAL_TERMS)
    shopping_matches = contains_any_phrase(raw_text, SHOPPING_DEAL_TERMS)
    consent_page_matches = contains_any_phrase(raw_text, CONSENT_OR_COOKIE_PAGE_NOISE_TERMS)
    amzn_retail_product_noise_matches = contains_any_phrase(title_desc_text, AMZN_RETAIL_PRODUCT_NOISE_TERMS) if ticker == "AMZN" else []
    material_business_context_matches = contains_any_phrase(raw_text, MATERIAL_BUSINESS_CONTEXT_TERMS)
    passing_matches = contains_any_phrase(raw_text, PASSING_MENTION_TERMS)
    product_context_matches = contains_any_phrase(title_desc_text, PRODUCT_CONTEXT_TERMS)
    weak_product_signal_matches = contains_any_phrase(title_desc_text, WEAK_PRODUCT_SIGNAL_TERMS)
    false_finance_phrase_matches = contains_any_phrase(raw_text, FALSE_FINANCE_PHRASES)
    false_finance_retail_context_matches = contains_any_phrase(raw_text, FALSE_FINANCE_RETAIL_CONTEXT_TERMS)
    broad_market_live_matches = contains_any_phrase(title_desc_text, BROAD_MARKET_LIVE_COVERAGE_TERMS)
    tsla_product_robot_matches = contains_any_phrase(title_desc_text, TSLA_PRODUCT_ROBOT_WEAK_TERMS) if ticker == "TSLA" else []
    media_release_noise_matches = contains_any_phrase(raw_text, MEDIA_RELEASE_NOISE_TERMS)
    excluded_source_matches = contains_any_phrase(f"{source}. {url}", EXCLUDED_SOURCE_PATTERNS)
    # v4.2.11: catch broad market/index recap articles where the target appears
    # alongside other companies or macro topics. These can be useful context,
    # but should not be treated as full company-specific investor evidence.
    title_norm_for_scope = normalize_article_text(title)
    title_desc_norm_for_scope = normalize_article_text(title_desc_text)
    broad_market_scope_terms = [
        "stock market", "weekly review", "market review", "key indexes", "dow jones", "s p 500",
        "nasdaq composite", "jobs report", "ai falters", "stocks in focus", "meta", "dow rises", "dow falls"
    ]
    broad_market_overview_context = bool(broad_market_live_matches) or any(phrase_in_text(term, title_desc_norm_for_scope) for term in broad_market_scope_terms)

    has_focal_company_evidence = bool(ticker_matches_focal or alias_matches_focal)
    has_raw_company_evidence = bool(ticker_matches_raw or alias_matches_raw)

    # Strong market evidence should mean the article is about the stock/business impact, not just a product feature.
    stock_market_terms = [
        "stock", "stocks", "shares", "share price", "stock price", "earnings", "revenue",
        "profit", "guidance", "analyst", "rating", "price target", "wall street",
        "trading", "premarket", "after-hours", "investor", "investors",
    ]
    market_context_matches = contains_any_phrase(raw_text, stock_market_terms)
    has_market_evidence = bool(finance_matches or strong_signal_matches or market_context_matches)

    # Passing mention: target company appears only outside title/description.
    passing_only_company_mention = has_raw_company_evidence and not has_focal_company_evidence

    title_norm = normalize_article_text(title)
    target_in_title = bool(find_ticker_mentions(ticker, title) or [alias for alias in aliases if phrase_in_text(alias, title_norm)])
    tsla_spacex_or_analyst_career_context = (
        ticker == "TSLA"
        and not target_in_title
        and (phrase_in_text("spacex", title_desc_norm) or phrase_in_text("dan ives", title_desc_norm) or phrase_in_text("wedbush", title_desc_norm))
        and not any(phrase_in_text(term, title_desc_norm) for term in ["upgrade", "downgrade", "price target", "rating", "earnings", "deliveries", "shares fall", "shares rise"])
    )

    score = 0.0
    score += 5.0 if ticker_matches_focal else 0.0
    score += 4.0 if alias_matches_focal else 0.0
    score += 2.0 if (ticker_matches_raw and not ticker_matches_focal) else 0.0
    score += 1.5 if (alias_matches_raw and not alias_matches_focal) else 0.0
    score += min(4.0, 1.0 * len(finance_matches))
    score += min(3.0, 1.5 * len(strong_signal_matches))
    score += min(1.5, 0.5 * len(weak_product_signal_matches))
    score -= min(4.0, 2.0 * len(irrelevant_matches))
    score -= min(4.0, 2.0 * len(shopping_matches))
    score -= min(2.0, 0.5 * len(passing_matches))
    score -= 3.0 if passing_only_company_mention else 0.0

    # v4.2.12: do not let Amazon marketplace/deal/product pages become stock sentiment.
    # A shopping/deal row can still survive if it has clear market/business context
    # such as "shares rise", earnings, AWS, Prime Day sales, analyst ratings, etc.
    #
    # Important: generic "stock" can be a false finance signal in retail language
    # such as "stock up on..." or "in stock". So for materiality, ignore generic
    # "stock"/"stocks" if those retail phrases are present unless stronger investor
    # evidence exists.
    true_material_business_context_matches = [
        match for match in material_business_context_matches
        if normalize_article_text(match) not in {"stock", "stocks"}
    ]
    has_material_business_context = bool(strong_signal_matches or true_material_business_context_matches)

    false_finance_retail_context = bool(false_finance_phrase_matches or false_finance_retail_context_matches)
    false_finance_shopping_noise = bool(
        false_finance_retail_context
        and not has_material_business_context
        and not bool(strong_signal_matches)
    )

    shopping_noise_without_business_context = bool(shopping_matches) and not has_material_business_context
    amzn_retail_product_noise = bool(amzn_retail_product_noise_matches) and not has_material_business_context
    consent_or_cookie_noise = bool(consent_page_matches)

    noisy = bool(
        noisy_legal_matches
        or irrelevant_matches
        or consent_or_cookie_noise
        or shopping_noise_without_business_context
        or amzn_retail_product_noise
        or media_release_noise_matches
        or excluded_source_matches
        or false_finance_shopping_noise
    )

    # Default classification.
    relevance_label = "irrelevant"
    include_in_score = "no"
    relevance_weight = 0.0
    article_type = "irrelevant_or_passing_mention"

    if noisy:
        relevance_label = "noisy"
        include_in_score = "no"
        relevance_weight = 0.0
        if consent_or_cookie_noise:
            article_type = "consent_or_cookie_page_noise"
        elif media_release_noise_matches or excluded_source_matches:
            article_type = "media_release_or_download_noise"
        elif false_finance_shopping_noise:
            article_type = "false_finance_shopping_noise"
        elif amzn_retail_product_noise or shopping_noise_without_business_context or shopping_matches:
            article_type = "retail_shopping_or_deal_noise"
        elif noisy_legal_matches:
            article_type = "legal_or_shopping_noise"
        else:
            article_type = "false_positive_noise"
    elif passing_only_company_mention:
        # The target was only a body-snippet/passing mention; do not let broad finance words include it.
        relevance_label = "irrelevant"
        include_in_score = "no"
        relevance_weight = 0.0
        article_type = "passing_mention_not_target_focused"
    elif has_focal_company_evidence and has_market_evidence and score >= max(float(min_relevance_score), 5.0):
        # Explicit stock/investor terms and target focus.
        strong_identity = bool(ticker_matches_focal and alias_matches_focal)
        truly_strong_signal = bool(strong_signal_matches and not product_false_positive_matches)

        if strong_identity or truly_strong_signal or len(market_context_matches) >= 2:
            relevance_label = "relevant"
            include_in_score = "yes"
            relevance_weight = 1.0
            article_type = "company_investor_news"
        else:
            relevance_label = "weakly_relevant"
            include_in_score = "reduced"
            relevance_weight = 0.5
            article_type = "multi_company_or_weak_signal"
    elif has_focal_company_evidence and score >= max(float(min_relevance_score) - 1.0, 4.0):
        # Target company is clearly the subject, but no clear investor/market catalyst.
        relevance_label = "weakly_relevant"
        include_in_score = "reduced"
        relevance_weight = 0.5
        if product_context_matches or weak_product_signal_matches:
            article_type = "product_or_business_update_weak_market_signal"
        else:
            article_type = "company_business_update_weak_market_signal"

    # Broad market/index recap articles may mention the target, but they are not
    # company-specific evidence. Keep them only as weak, reduced-weight context if
    # the company is explicitly in the title/description.
    if broad_market_overview_context and include_in_score != "no":
        relevance_label = "weakly_relevant"
        include_in_score = "reduced"
        relevance_weight = min(float(relevance_weight), 0.22) if relevance_weight else 0.22
        article_type = "broad_market_overview_weak_signal"
        score = min(score, 5.0)

    # Broad market live-coverage articles get an even stricter deboost.
    if broad_market_live_matches and include_in_score != "no":
        relevance_label = "weakly_relevant"
        include_in_score = "reduced"
        relevance_weight = min(float(relevance_weight), 0.18) if relevance_weight else 0.18
        article_type = "broad_market_live_coverage_weak_signal"
        score = min(score, 4.8)

    # v4.2.11: if the target company is not in the headline, but only appears in the
    # description/snippet as a partner, customer, competitor, or contextual mention, do not treat the
    # article as full company-specific investor news. Example: a Palantir stock-upgrade headline that
    # mentions Nvidia only as a strategic partner should be weak/reduced for NVDA, not full NVDA news.
    target_in_description = bool(find_ticker_mentions(ticker, description) or [alias for alias in aliases if phrase_in_text(alias, normalize_article_text(description))])
    secondary_target_context = (
        include_in_score != "no"
        and has_focal_company_evidence
        and not target_in_title
        and target_in_description
        and has_market_evidence
    )
    if secondary_target_context:
        relevance_label = "weakly_relevant"
        include_in_score = "reduced"
        relevance_weight = min(float(relevance_weight), 0.40) if relevance_weight else 0.40
        article_type = "secondary_target_mention_weak_signal"
        score = min(score, 5.0)

    # Tesla product/robot/Optimus articles are business-relevant, but usually weaker than deliveries, earnings,
    # analyst ratings, or stock-reaction stories unless they explicitly contain those investor catalysts.
    explicit_tsla_market_terms = [
        "stock", "shares", "earnings", "deliveries", "delivery", "sales",
        "price target", "rating", "upgrade", "downgrade", "revenue", "profit",
        "guidance", "wall street", "investor", "investors",
    ]
    if tsla_product_robot_matches and include_in_score != "no" and not any(phrase_in_text(term, title_desc_norm) for term in explicit_tsla_market_terms):
        relevance_label = "weakly_relevant"
        include_in_score = "reduced"
        relevance_weight = min(float(relevance_weight), 0.40) if relevance_weight else 0.40
        article_type = "product_or_business_update_weak_market_signal"
        score = min(score, 5.5)

    # TSLA/SpaceX or analyst-career articles often mention Tesla only as background.
    # v4.2.11: exclude these from scoreable TSLA sentiment unless the title/description has
    # explicit Tesla stock, delivery, earnings, rating, or market-reaction context.
    if tsla_spacex_or_analyst_career_context:
        relevance_label = "noisy"
        include_in_score = "no"
        relevance_weight = 0.0
        article_type = "tsla_background_or_spacex_noise"
        score = min(score, 3.0)

    reasons = []
    if ticker_matches_focal:
        reasons.append("ticker_match_in_title_or_description")
    elif ticker_matches_raw:
        reasons.append("ticker_match_body_or_source_only")
    if alias_matches_focal:
        reasons.append("company_alias_match_in_title_or_description")
    elif alias_matches_raw:
        reasons.append("company_alias_match_body_or_source_only")
    if finance_matches:
        reasons.append("finance_term_match")
    if strong_signal_matches:
        reasons.append("strong_investor_signal_match")
    if product_context_matches:
        reasons.append("product_context")
    if weak_product_signal_matches:
        reasons.append("weak_product_business_signal")
    if product_false_positive_matches:
        reasons.append("product_upgrade_not_analyst_upgrade")
    if passing_only_company_mention:
        reasons.append("passing_company_mention_only")
    if passing_matches:
        reasons.append("broad_market_or_passing_mention")
    if broad_market_live_matches:
        reasons.append("broad_market_live_coverage_deboost")
    if tsla_product_robot_matches:
        reasons.append("tsla_product_robot_weak_signal_deboost")
    if tsla_spacex_or_analyst_career_context:
        reasons.append("tsla_spacex_or_analyst_background_only")
    if 'secondary_target_context' in locals() and secondary_target_context:
        reasons.append("target_secondary_to_headline_subject_deboost")
    if noisy_legal_matches:
        reasons.append("legal_ad_noise")
    if shopping_matches:
        reasons.append("shopping_or_deal_noise")
    if consent_page_matches:
        reasons.append("consent_or_cookie_page_noise")
    if amzn_retail_product_noise_matches:
        reasons.append("amzn_retail_product_page_signal")
    if media_release_noise_matches:
        reasons.append("media_release_or_download_noise")
    if excluded_source_matches:
        reasons.append("excluded_source_pattern")
    if false_finance_retail_context_matches:
        reasons.append("retail_context_false_finance_signal")
    if true_material_business_context_matches or strong_signal_matches:
        reasons.append("material_business_context")
    elif material_business_context_matches and false_finance_phrase_matches:
        reasons.append("generic_stock_word_in_false_finance_context")
    if irrelevant_matches:
        reasons.append("possible_false_positive_penalty")
    if false_finance_phrase_matches:
        reasons.append("false_finance_phrase_match")
    if false_finance_shopping_noise:
        reasons.append("false_finance_shopping_noise")
    if not reasons:
        reasons.append("no_relevance_evidence")

    return {
        "relevance_score": round(float(score), 2),
        "is_relevant": bool(include_in_score != "no"),
        "relevance_label": relevance_label,
        "include_in_score": include_in_score,
        "relevance_weight": relevance_weight,
        "article_type": article_type,
        "relevance_reason": ", ".join(reasons),
        "matched_aliases": "; ".join(alias_matches_focal[:8] or alias_matches_raw[:8]),
        "matched_finance_terms": "; ".join(finance_matches[:12]),
        "matched_strong_signal_terms": "; ".join(strong_signal_matches[:12]),
        "possible_false_positive_terms": "; ".join((irrelevant_matches + noisy_legal_matches + shopping_matches + consent_page_matches + amzn_retail_product_noise_matches + product_false_positive_matches)[:12]),
    }

def filter_relevant_news(news_df, ticker, company=None, min_relevance_score=5.0, verbose=True):
    """Deduplicate, classify relevance/noise, and keep scoreable NewsAPI results.

    v4.2 keeps only articles with include_in_score != 'no'. Weakly relevant rows remain,
    but get relevance_weight=0.5 so they do not overpower primary company news.
    """
    ticker = ticker.upper()
    if news_df.empty:
        return news_df.copy()

    df = news_df.copy()
    for col in ["url", "title", "description", "content", "source"]:
        if col not in df.columns:
            df[col] = ""

    df["url_normalized"] = df["url"].apply(normalize_url_for_dedupe)
    df["title_normalized"] = df["title"].apply(normalize_title_for_dedupe)
    df["description_normalized"] = df["description"].apply(normalize_article_text).str[:250]
    df["story_key"] = df["title_normalized"] + " | " + df["description_normalized"]

    before_dedup = len(df)
    df = df.sort_values("publishedAt", ascending=False)
    if df["url_normalized"].str.len().gt(0).any():
        df = df.drop_duplicates(subset=["url_normalized"], keep="first")
    df = df.drop_duplicates(subset=["story_key"], keep="first")
    after_dedup = len(df)

    relevance_rows = df.apply(
        lambda row: calculate_article_relevance(
            row,
            ticker=ticker,
            company=company,
            min_relevance_score=min_relevance_score,
        ),
        axis=1,
        result_type="expand",
    )

    df = pd.concat([df.reset_index(drop=True), relevance_rows.reset_index(drop=True)], axis=1)

    # Shadow mode: append v1 diagnostics while legacy fields remain authoritative.
    df = apply_relevance_classifier_shadow(df, ticker=ticker, company=company)
    filtered_df = df[df["include_in_score"] != "no"].copy()
    rejected_df = df[df["include_in_score"] == "no"].copy()

    filtered_df = add_story_cluster_metadata(filtered_df, ticker=ticker, company=company)

    if verbose:
        print(
            f"News relevance filter for {ticker}: "
            f"{len(news_df)} raw -> {after_dedup} unique -> {len(filtered_df)} scoreable."
        )
        if not filtered_df.empty:
            print(
                "Relevance mix: "
                + ", ".join(f"{k}={v}" for k, v in filtered_df["relevance_label"].value_counts().to_dict().items())
            )
            print(f"Average relevance score: {filtered_df['relevance_score'].mean():.2f}")
            if "story_cluster_id" in filtered_df.columns:
                print(f"Unique story clusters: {filtered_df['story_cluster_id'].nunique()} / {len(filtered_df)} scoreable rows")
        if not rejected_df.empty:
            print(f"Rejected {len(rejected_df)} irrelevant/noisy articles before sentiment scoring.")

    filtered_df.attrs["rejected_count"] = int(len(rejected_df))
    filtered_df.attrs["deduplicated_count"] = int(before_dedup - after_dedup)
    filtered_df.attrs["relevance_policy"] = "Mood v4.2.11 strict audit policy + event-level weighting"
    return filtered_df.drop(
        columns=["url_normalized", "title_normalized", "description_normalized", "story_key"],
        errors="ignore",
    ).reset_index(drop=True)

def build_newsapi_query(ticker):
    """Build a compact NewsAPI query for company identity + market context."""
    ticker = resolve_ticker(ticker)
    company = TICKER_COMPANIES.get(ticker, ticker)
    aliases = get_aliases_for_ticker(ticker, company=company)

    identity_terms = [ticker, company] + aliases[:3]
    identity_terms = list(dict.fromkeys([term for term in identity_terms if term]))
    identity_query = " OR ".join([f'"{term}"' if " " in term else term for term in identity_terms])
    market_query = "stock OR shares OR earnings OR revenue OR analyst OR investors OR market"

    return f"({identity_query}) AND ({market_query})"


def get_news_data(
    ticker,
    days_back=7,
    page_size=100,
    min_relevance_score=5.0,
    apply_relevance_filter=True,
):
    """Pull recent NewsAPI articles, then deduplicate and filter for stock relevance."""
    api_key = sync_runtime_api_keys().get("NEWS_API_KEY") and NEWS_API_KEY
    if not api_key:
        raise ValueError(
            "NEWS_API_KEY is not loaded. Add it under Colab Secrets as NEWS_API_KEY, "
            "or set os.environ['NEWS_API_KEY'] before calling get_mood_report(..., include_news=True)."
        )

    ticker = resolve_ticker(ticker)
    company = TICKER_COMPANIES.get(ticker, ticker)
    query = build_newsapi_query(ticker)

    days_back = int(days_back)
    page_size = int(min(max(page_size, 1), 100))

    from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
    to_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    params = {
        "q": query,
        "from": from_date,
        "to": to_date,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "searchIn": "title,description,content",
        "apiKey": api_key,
    }

    response = requests.get("https://newsapi.org/v2/everything", params=params, timeout=30)
    if response.status_code != 200:
        raise Exception(f"NewsAPI error {response.status_code}: {response.text}")

    articles = response.json().get("articles", [])
    rows = []
    for article in articles:
        rows.append({
            "Ticker": ticker,
            "Company": company,
            "publishedAt": article.get("publishedAt"),
            "source": article.get("source", {}).get("name"),
            "author": article.get("author"),
            "title": article.get("title"),
            "description": article.get("description"),
            "url": article.get("url"),
            "content": article.get("content"),
        })

    news_df = pd.DataFrame(rows)
    if news_df.empty:
        raise ValueError(f"No NewsAPI articles found for {ticker}. Try increasing days_back or page_size.")

    news_df["publishedAt"] = pd.to_datetime(news_df["publishedAt"], errors="coerce", utc=True)
    news_df = news_df.dropna(subset=["publishedAt"]).copy()
    news_df["date"] = news_df["publishedAt"].dt.date
    news_df["text_for_sentiment"] = (
        news_df["title"].fillna("") + ". " +
        news_df["description"].fillna("") + ". " +
        news_df["content"].fillna("")
    )

    if apply_relevance_filter:
        news_df = filter_relevant_news(
            news_df,
            ticker=ticker,
            company=company,
            min_relevance_score=min_relevance_score,
            verbose=True,
        )

    if news_df.empty:
        raise ValueError(
            f"NewsAPI returned articles for {ticker}, but none passed the relevance filter. "
            "Try increasing days_back/page_size or lowering min_relevance_score slightly."
        )

    return news_df


# Initialize VADER. If the lexicon is unavailable in an offline environment,
# fall back to a tiny finance-oriented sentiment scorer so the notebook remains Run-All safe.
class SimpleFinanceSentimentAnalyzer:
    def __init__(self):
        self.positive_words = set("""
            bullish bull buy bought buying upside rally rallies gain gains gained growth strong stronger beat beats
            positive optimism optimistic upgrade upgraded outperform record profit profitable profits revenue momentum
            confidence confident opportunity opportunities support breakout recover recovery improved improving
        """.split())
        self.negative_words = set("""
            bearish bear sell sold selling downside crash crashes drop drops dropped loss losses weak weaker miss missed
            negative pessimism pessimistic downgrade downgraded underperform lawsuit probe fine risk risks risky concern
            concerns uncertainty volatile volatility pressure decline declining deteriorate deteriorating caution
        """.split())

    def polarity_scores(self, text):
        text = clean_text(text).lower() if 'clean_text' in globals() else str(text).lower()
        tokens = text.split()
        if not tokens:
            return {"compound": 0.0}
        pos = sum(1 for t in tokens if t in self.positive_words)
        neg = sum(1 for t in tokens if t in self.negative_words)
        raw = pos - neg
        compound = raw / max(5, pos + neg + 3)
        return {"compound": max(-1.0, min(1.0, compound))}

try:
    sia = SentimentIntensityAnalyzer()
except LookupError:
    try:
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
    except Exception:
        print("Warning: VADER lexicon unavailable. Using SimpleFinanceSentimentAnalyzer fallback.")
        sia = SimpleFinanceSentimentAnalyzer()



def clean_text(text):
    """Clean text before VADER scoring. Reused for news and social posts."""
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\$", "", text)
    text = re.sub(r"[^A-Za-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def classify_vader_score(score):
    """Classify VADER compound score into positive/negative/neutral."""
    if score > 0.05:
        return "positive"
    if score < -0.05:
        return "negative"
    return "neutral"


def score_text_sentiment(df, text_col="text_for_sentiment"):
    """Apply VADER compound sentiment scoring to any DataFrame with a text column."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if text_col not in out.columns:
        raise ValueError(f"Missing required text column: {text_col}")
    out["clean_text"] = out[text_col].fillna("").apply(clean_text)
    out["sentiment_score"] = out["clean_text"].apply(lambda x: sia.polarity_scores(x)["compound"])
    out["sentiment_label"] = out["sentiment_score"].apply(classify_vader_score)
    return out



def normalize_model_label(label):
    """Normalize Hugging Face sentiment labels to positive/neutral/negative."""
    label = str(label).strip().lower()
    if label in {"positive", "pos", "label_2", "2"} or "positive" in label:
        return "positive"
    if label in {"neutral", "neu", "label_1", "1"} or "neutral" in label:
        return "neutral"
    if label in {"negative", "neg", "label_0", "0"} or "negative" in label:
        return "negative"
    return "neutral"


def _get_article_pipeline(model_key):
    """Lazy-load a finance-specific sentiment pipeline."""
    if model_key in _ARTICLE_SCORER_CACHE:
        return _ARTICLE_SCORER_CACHE[model_key]
    model_name = ARTICLE_SCORER_MODELS[model_key]
    try:
        from transformers import pipeline
        pipe = pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)
        _ARTICLE_SCORER_CACHE[model_key] = pipe
        return pipe
    except Exception as exc:
        raise RuntimeError(
            f"Could not load article scorer {model_key} ({model_name}). "
            "In Colab, set INSTALL_PACKAGES=True or run: pip install transformers. "
            f"Original error: {exc}"
        )


def _pipeline_predict_probabilities(model_key, texts, batch_size=8):
    """Return normalized label/prob/score rows for a list of article texts."""
    pipe = _get_article_pipeline(model_key)
    clean_texts = [str(x or "")[:1200] for x in texts]
    try:
        raw = pipe(clean_texts, truncation=True, batch_size=batch_size, top_k=None)
    except TypeError:
        # Older transformers versions use return_all_scores=True.
        raw = pipe(clean_texts, truncation=True, batch_size=batch_size, return_all_scores=True)

    rows = []
    for item in raw:
        if isinstance(item, dict):
            score_map = {normalize_model_label(item.get("label")): float(item.get("score", 0.0))}
        else:
            score_map = {}
            for pred in item:
                score_map[normalize_model_label(pred.get("label"))] = float(pred.get("score", 0.0))
        pos = float(score_map.get("positive", 0.0))
        neu = float(score_map.get("neutral", 0.0))
        neg = float(score_map.get("negative", 0.0))
        # Normalize in case model returns only top label or unnormalized values.
        total = pos + neu + neg
        if total > 0:
            pos, neu, neg = pos / total, neu / total, neg / total
        label_scores = {"positive": pos, "neutral": neu, "negative": neg}
        pred_label = max(label_scores, key=label_scores.get)
        confidence = float(label_scores[pred_label])
        continuous = float(pos - neg)
        rows.append({
            f"{model_key}_label": pred_label,
            f"{model_key}_confidence": confidence,
            f"{model_key}_score": continuous,
            f"{model_key}_positive_probability": pos,
            f"{model_key}_neutral_probability": neu,
            f"{model_key}_negative_probability": neg,
        })
    return pd.DataFrame(rows)


def _score_articles_with_vader_debug(texts):
    rows = []
    for text in texts:
        score = float(sia.polarity_scores(clean_text(str(text or "")))["compound"])
        rows.append({
            "vader_baseline_label": classify_vader_score(score),
            "vader_baseline_confidence": abs(score),
            "vader_baseline_score": score,
        })
    return pd.DataFrame(rows)


def apply_article_ensemble(row):
    """Combine DistilRoBERTa primary and Prosus secondary into a product-safe final article score."""
    distil_label = row.get("distilroberta_financial_news_label")
    prosus_label = row.get("prosus_finbert_label")
    distil_score = row.get("distilroberta_financial_news_score")
    prosus_score = row.get("prosus_finbert_score")
    distil_conf = row.get("distilroberta_financial_news_confidence")
    prosus_conf = row.get("prosus_finbert_confidence")

    # If finance-specific models are unavailable, use VADER as fallback but mark it clearly.
    if pd.isna(distil_label) and pd.isna(prosus_label):
        label = row.get("vader_baseline_label", "neutral")
        score = float(row.get("vader_baseline_score", 0.0) or 0.0)
        return pd.Series({
            "sentiment_label": label,
            "sentiment_score": score,
            "article_sentiment_label": label,
            "article_sentiment_score": score,
            "article_sentiment_strength": "weak" if abs(score) < 0.35 else "medium",
            "article_model_agreement": "vader_fallback_only",
            "article_model_confidence": float(row.get("vader_baseline_confidence", abs(score)) or 0.0),
            "article_scoring_policy": "vader_fallback_only",
        })

    # Single finance model fallback.
    if pd.isna(prosus_label):
        label = distil_label
        score = float(distil_score or 0.0)
        agreement = "distil_only"
        confidence = float(distil_conf or 0.0) * 0.85
    elif pd.isna(distil_label):
        label = prosus_label
        score = float(prosus_score or 0.0)
        agreement = "prosus_only"
        confidence = float(prosus_conf or 0.0) * 0.85
    elif distil_label == prosus_label:
        label = distil_label
        score = float(np.nanmean([distil_score, prosus_score]))
        agreement = "finance_models_agree"
        confidence = float(np.nanmean([distil_conf, prosus_conf]))
    elif "neutral" in {distil_label, prosus_label}:
        # Primary model wins, but the disagreement weakens confidence and score magnitude.
        directional_label = distil_label if distil_label != "neutral" else prosus_label
        directional_score = float(distil_score if distil_label != "neutral" else prosus_score)
        label = directional_label
        score = directional_score * 0.55
        agreement = "one_model_neutral"
        confidence = float(np.nanmean([distil_conf, prosus_conf])) * 0.65
    else:
        # Positive vs negative conflict: treat as mixed/uncertain and do not let it move the score strongly.
        label = "neutral"
        score = float(np.nanmean([distil_score, prosus_score])) * 0.25
        agreement = "finance_models_conflict"
        confidence = float(np.nanmean([distil_conf, prosus_conf])) * 0.45

    strength_abs = abs(score)
    if strength_abs >= 0.70:
        strength = "strong"
    elif strength_abs >= 0.30:
        strength = "medium"
    else:
        strength = "weak"

    return pd.Series({
        "sentiment_label": label,
        "sentiment_score": float(max(-1.0, min(1.0, score))),
        "article_sentiment_label": label,
        "article_sentiment_score": float(max(-1.0, min(1.0, score))),
        "article_sentiment_strength": strength,
        "article_model_agreement": agreement,
        "article_model_confidence": round(float(max(0.0, min(1.0, confidence))), 4),
        "article_scoring_policy": "distilroberta_primary_prosus_secondary_ensemble",
    })



def _event_base_weight_for_article(row):
    """Base event weight from relevance/article type before coverage boost.

    The goal is to count one underlying event once, while still treating a direct
    earnings/deliveries/stock-reaction story as more important than a product rumor
    or broad market live-coverage mention.
    """
    include = str(row.get("include_in_score", "yes")).lower()
    if include == "no":
        return 0.0
    article_type = str(row.get("article_type", "")).lower()
    relevance_label = str(row.get("relevance_label", "relevant")).lower()

    reasons = str(row.get("relevance_reason", "")).lower()

    # Broad live-market mentions and secondary product/robotics updates should not
    # overpower a clustered material event such as deliveries/earnings.
    if "broad_market_live_coverage" in article_type:
        return 0.14
    if "broad_market_overview" in article_type:
        return 0.18
    if "tsla_product_robot_weak_signal_deboost" in reasons:
        return 0.25
    if "product_or_business_update" in article_type:
        return 0.30
    if "company_business_update" in article_type:
        return 0.40
    if "multi_company" in article_type or relevance_label == "weakly_relevant":
        return 0.50
    if "company_investor_news" in article_type:
        return 1.00
    return 0.50


def _event_weight_cap(base_weight):
    """Cap event contribution by event materiality."""
    base_weight = float(base_weight or 0.0)
    if base_weight >= 0.90:
        return 1.45
    if base_weight >= 0.50:
        return 0.70
    if base_weight >= 0.35:
        return 0.40
    return 0.32


def apply_event_level_article_weights(out):
    """Assign article weights using event-level aggregation.

    v4.2.6 divided repeated story coverage by cluster size, but that caused single
    secondary stories to overpower large material event clusters. v4.2.11 fixes this
    by assigning a capped weight to each event cluster, then distributing that event
    weight across articles in the cluster according to relevance, model agreement,
    and confidence. v4.2.11 further deboosts weak single-story product/robotics, broad-market overview mentions, and
    broad live-market mentions so they do not overpower material event clusters.
    """
    if out is None or out.empty:
        return out
    out = out.copy()

    if "story_cluster_id" not in out.columns:
        out["story_cluster_id"] = [f"row_{i}" for i in range(len(out))]
        out["story_cluster_size"] = 1
        out["coverage_count"] = 1

    agreement_factor = out["article_model_agreement"].map({
        "finance_models_agree": 1.0,
        "one_model_neutral": 0.70,
        "distil_only": 0.80,
        "prosus_only": 0.80,
        "finance_models_conflict": 0.35,
        "vader_fallback_only": 0.45,
    }).fillna(0.60).astype(float)
    confidence_factor = (0.5 + 0.5 * pd.to_numeric(out["article_model_confidence"], errors="coerce").fillna(0.5)).clip(0.0, 1.0)
    relevance_factor = pd.to_numeric(out.get("relevance_weight", 1.0), errors="coerce").fillna(1.0).clip(lower=0.0, upper=1.0)

    out["event_article_quality"] = (agreement_factor * confidence_factor * relevance_factor).clip(lower=0.01)
    out["event_base_weight"] = out.apply(_event_base_weight_for_article, axis=1).astype(float)

    out["event_cluster_weight"] = 0.0
    out["event_row_share"] = 0.0
    out["story_cluster_weight"] = 0.0
    out["article_weight"] = 0.0

    for cluster_id, g in out.groupby("story_cluster_id", dropna=False):
        idx = g.index
        cluster_size = max(1, len(g))
        base_weight = float(g["event_base_weight"].max())
        # Coverage should increase confidence/evidence slightly, not multiply sentiment linearly.
        coverage_boost = 1.0 + min(0.35, 0.12 * np.log1p(cluster_size))
        event_weight = min(_event_weight_cap(base_weight), base_weight * coverage_boost)

        q = g["event_article_quality"].astype(float)
        qsum = float(q.sum())
        shares = q / qsum if qsum > 0 else pd.Series([1.0 / cluster_size] * cluster_size, index=idx)

        out.loc[idx, "event_cluster_weight"] = event_weight
        out.loc[idx, "event_row_share"] = shares.values
        out.loc[idx, "story_cluster_weight"] = event_weight / cluster_size
        out.loc[idx, "article_weight"] = (event_weight * shares).values

    out["article_weight"] = pd.to_numeric(out["article_weight"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.45)
    out["event_weighting_policy"] = "event_level_capped_weight_distributed_by_relevance_agreement_confidence"
    return out


def score_articles_finance_ensemble(news_df, text_col="text_for_sentiment", use_vader_debug=True, batch_size=8):
    """Score NewsAPI articles using DistilRoBERTa primary + Prosus FinBERT secondary.

    If transformers/model loading fails, the function falls back to VADER and records the warning.
    """
    if news_df is None or news_df.empty:
        return pd.DataFrame()
    out = news_df.copy().reset_index(drop=True)
    if text_col not in out.columns:
        raise ValueError(f"Missing required text column: {text_col}")
    out["clean_text"] = out[text_col].fillna("").apply(clean_text)
    texts = out["clean_text"].tolist()

    scorer_errors = []
    if use_vader_debug:
        out = pd.concat([out, _score_articles_with_vader_debug(texts)], axis=1)

    for model_key in ["distilroberta_financial_news", "prosus_finbert"]:
        try:
            preds = _pipeline_predict_probabilities(model_key, texts, batch_size=batch_size)
            out = pd.concat([out, preds.reset_index(drop=True)], axis=1)
        except Exception as exc:
            scorer_errors.append(f"{model_key}: {exc}")
            out[f"{model_key}_label"] = np.nan
            out[f"{model_key}_confidence"] = np.nan
            out[f"{model_key}_score"] = np.nan
            out[f"{model_key}_positive_probability"] = np.nan
            out[f"{model_key}_neutral_probability"] = np.nan
            out[f"{model_key}_negative_probability"] = np.nan

    ensemble = out.apply(apply_article_ensemble, axis=1)
    out = pd.concat([out, ensemble], axis=1)

    # Final article weights are event-level capped weights. Repeated coverage contributes
    # to evidence/coverage metadata, but each underlying event has a capped total impact.
    if "relevance_weight" not in out.columns:
        out["relevance_weight"] = 1.0
    out = apply_event_level_article_weights(out)
    out["article_scorer_errors"] = " | ".join(scorer_errors)
    return out


def score_news_sentiment(news_df):
    """Apply the Mood v4.2 finance-specific article ensemble to NewsAPI articles."""
    return score_articles_finance_ensemble(news_df, text_col="text_for_sentiment", use_vader_debug=True)

def score_social_sentiment(posts_df):
    """Apply VADER scoring to social posts/tweets."""
    return score_text_sentiment(posts_df, text_col="text_for_sentiment")


def aggregate_daily_sentiment(scored_df, timestamp_col="publishedAt", count_label="item_count"):
    """Aggregate scored news/social rows into daily trend features.

    If article_weight exists, news aggregates use weighted sentiment and weighted ratios while
    still retaining raw item_count for evidence volume.
    """
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()
    df = scored_df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce", utc=True)
    df = df.dropna(subset=[timestamp_col]).copy()
    if df.empty:
        return pd.DataFrame()
    df["date"] = df[timestamp_col].dt.date
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    df = df.dropna(subset=["sentiment_score"])
    if df.empty:
        return pd.DataFrame()
    if "article_weight" in df.columns:
        df["_w"] = pd.to_numeric(df["article_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)
    else:
        df["_w"] = 1.0

    rows = []
    for date, g in df.groupby("date"):
        w = g["_w"].astype(float)
        scores = g["sentiment_score"].astype(float)
        wsum = float(w.sum())
        if wsum > 0:
            avg = float((scores * w).sum() / wsum)
            variance = float(((w * (scores - avg) ** 2).sum()) / wsum) if len(g) > 1 else 0.0
            vol = float(np.sqrt(max(0.0, variance)))
            pos_count = float(w[g["sentiment_label"] == "positive"].sum())
            neg_count = float(w[g["sentiment_label"] == "negative"].sum())
            neu_count = float(w[g["sentiment_label"] == "neutral"].sum())
            pos_ratio = pos_count / wsum
            neg_ratio = neg_count / wsum
            neu_ratio = neu_count / wsum
        else:
            avg = float(scores.mean())
            vol = float(scores.std()) if len(g) > 1 else 0.0
            pos_count = float((g["sentiment_label"] == "positive").sum())
            neg_count = float((g["sentiment_label"] == "negative").sum())
            neu_count = float((g["sentiment_label"] == "neutral").sum())
            denom = max(1, len(g))
            pos_ratio, neg_ratio, neu_ratio = pos_count / denom, neg_count / denom, neu_count / denom

        rows.append({
            "date": date,
            "avg_sentiment": avg,
            "item_count": int(len(g)),
            "weighted_item_count": round(wsum, 3),
            "sentiment_volatility": vol,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "neutral_count": neu_count,
            "positive_ratio": pos_ratio,
            "negative_ratio": neg_ratio,
            "neutral_ratio": neu_ratio,
        })

    daily = pd.DataFrame(rows)
    if count_label != "item_count":
        daily[count_label] = daily["item_count"]
    return daily.sort_values("date").reset_index(drop=True)
# -----------------------------
# Social / Tweet sentiment module
# -----------------------------

SOCIAL_FINANCE_TERMS = list(dict.fromkeys(FINANCE_TERMS + [
    "call", "calls", "put", "puts", "options", "short", "shorts", "long", "breakout",
    "dip", "rally", "squeeze", "moon", "crash", "pump", "dump", "earnings", "guidance",
    "beat", "miss", "bagholder", "bull", "bear", "price action", "support", "resistance",
]))


def build_x_query(ticker):
    """Build an X/Twitter recent-search query for a ticker/company."""
    identity = resolve_stock_identity(ticker)
    ticker = identity["ticker"]
    company = identity["company"]
    aliases = identity["aliases"][:4]

    terms = [f"${ticker}", f'"{ticker} stock"']
    if company and company != ticker:
        terms.append(f'"{company}"')
        terms.append(f'"{company} stock"')
    terms += [f'"{a}"' if " " in a else a for a in aliases[:3] if a not in [ticker, f"${ticker}"]]
    terms = list(dict.fromkeys(terms))[:8]
    return f"({' OR '.join(terms)}) lang:en -is:retweet"


def calculate_social_relevance(row, ticker, company=None, min_relevance_score=4.0):
    """Score whether a tweet/social post is relevant to the target stock."""
    ticker = str(ticker).upper()
    company = company or TICKER_COMPANIES.get(ticker, ticker)
    text = row.get("text", row.get("content", row.get("title", "")))
    raw_text = "" if pd.isna(text) else str(text)
    normalized_text = normalize_article_text(raw_text)

    cashtag_match = bool(re.search(rf"\${re.escape(ticker)}\b", raw_text, flags=re.IGNORECASE))
    ticker_matches = find_ticker_mentions(ticker, raw_text)
    aliases = get_aliases_for_ticker(ticker, company=company) + generate_generic_aliases(ticker, company=company)
    alias_matches = [alias for alias in list(dict.fromkeys(aliases)) if phrase_in_text(alias, normalized_text)]
    finance_matches = [term for term in SOCIAL_FINANCE_TERMS if phrase_in_text(term, normalized_text)]
    irrelevant_terms = IRRELEVANT_TERMS_BY_TICKER.get(ticker, [])
    irrelevant_matches = [term for term in irrelevant_terms if phrase_in_text(term, normalized_text)]

    score = 0.0
    score += 6.0 if cashtag_match else 0.0
    score += 3.0 if ticker_matches else 0.0
    score += 3.0 if alias_matches else 0.0
    score += min(4.0, 1.0 * len(finance_matches))
    score -= min(4.0, 2.0 * len(irrelevant_matches))

    has_identity = cashtag_match or bool(ticker_matches) or bool(alias_matches)
    has_finance_context = bool(finance_matches) or cashtag_match
    is_relevant = has_identity and has_finance_context and score >= min_relevance_score

    reasons = []
    if cashtag_match:
        reasons.append("cashtag_match")
    if ticker_matches:
        reasons.append("ticker_match")
    if alias_matches:
        reasons.append("company_alias_match")
    if finance_matches:
        reasons.append("finance_term_match")
    if irrelevant_matches:
        reasons.append("possible_false_positive_penalty")
    if not reasons:
        reasons.append("no_relevance_evidence")

    return {
        "relevance_score": round(score, 2),
        "is_relevant": bool(is_relevant),
        "relevance_reason": ", ".join(reasons),
        "matched_aliases": "; ".join(alias_matches[:8]),
        "matched_finance_terms": "; ".join(finance_matches[:12]),
        "possible_false_positive_terms": "; ".join(irrelevant_matches[:8]),
    }


def filter_relevant_social_posts(posts_df, ticker, company=None, min_relevance_score=4.0, verbose=True):
    """Deduplicate and filter social posts before sentiment scoring."""
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()

    ticker = resolve_ticker(ticker)
    company = company or TICKER_COMPANIES.get(ticker, ticker)
    df = posts_df.copy()
    df["text_normalized"] = df.get("text", pd.Series([""] * len(df))).fillna("").apply(normalize_article_text)
    df = df.sort_values("publishedAt", ascending=False)
    before_dedup = len(df)
    if "post_id" in df.columns:
        df = df.drop_duplicates(subset=["post_id"], keep="first")
    df = df.drop_duplicates(subset=["text_normalized"], keep="first")
    after_dedup = len(df)

    relevance_rows = df.apply(
        lambda row: calculate_social_relevance(
            row,
            ticker=ticker,
            company=company,
            min_relevance_score=min_relevance_score,
        ),
        axis=1,
        result_type="expand",
    )
    df = pd.concat([df.reset_index(drop=True), relevance_rows.reset_index(drop=True)], axis=1)
    relevant_df = df[df["is_relevant"]].copy().reset_index(drop=True)

    if verbose:
        print(
            f"Social relevance filter for {ticker}: raw={len(posts_df)}, "
            f"unique={after_dedup}/{before_dedup}, relevant={len(relevant_df)}, rejected={after_dedup - len(relevant_df)}"
        )
    return relevant_df


def make_demo_social_posts(ticker, days_back=7):
    """Built-in fake social dataset for dashboard/offline development. Does not call any API."""
    identity = resolve_stock_identity(ticker)
    ticker = identity["ticker"]
    company = identity["company"]
    now = datetime.now(timezone.utc)
    templates = [
        f"${ticker} sentiment looking strong today. People are still buying the dip after recent news.",
        f"{company} stock has bullish chatter again, but I want to see more confirmation.",
        f"Watching ${ticker} shares this week. Momentum looks better than last week.",
        f"Not convinced on ${ticker}. Valuation feels stretched and investors seem nervous.",
        f"{company} earnings expectations are getting a lot of positive attention.",
        f"Mixed thoughts on ${ticker}; some traders are bullish but the risk is still there.",
        f"Analysts talking about {company} again. Could be a watchlist candidate.",
        f"Bearish on ${ticker} short term. Too much uncertainty around guidance.",
        f"${ticker} bulls are active today. Social volume is definitely picking up.",
        f"Holding off on {company} stock until sentiment becomes clearer.",
        f"Strong positive reaction to {company} news from retail investors.",
        f"Some negative posts about ${ticker}, but the overall discussion still seems constructive.",
    ]
    rows = []
    for i, text in enumerate(templates):
        published = now - timedelta(hours=6 * i)
        if (now - published).days > int(days_back):
            continue
        rows.append({
            "Ticker": ticker,
            "Company": company,
            "publishedAt": published.isoformat(),
            "source": "Demo Social",
            "platform": "demo_x",
            "author": f"demo_user_{i+1}",
            "post_id": f"demo_{ticker}_{i+1}",
            "title": text[:120],
            "description": text,
            "text": text,
            "content": text,
            "url": "",
        })
    return pd.DataFrame(rows)


def fetch_x_recent_posts(ticker, days_back=7, max_results=50, min_relevance_score=4.0):
    """Fetch recent X/Twitter posts using the official recent-search API, if a bearer token is available."""
    if not X_BEARER_TOKEN:
        raise ValueError("X_BEARER_TOKEN is not loaded. Use provider='demo' or add X_BEARER_TOKEN to Colab Secrets.")

    ticker = resolve_ticker(ticker)
    company = TICKER_COMPANIES.get(ticker, ticker)
    max_results = int(min(max(max_results, 10), 100))
    days_back = int(min(max(days_back, 1), 7))  # recent search is designed for short recent windows
    start_time = (datetime.now(timezone.utc) - timedelta(days=days_back)).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    params = {
        "query": build_x_query(ticker),
        "max_results": max_results,
        "start_time": start_time,
        "tweet.fields": "created_at,lang,public_metrics,author_id",
    }
    headers = {"Authorization": f"Bearer {x_token}"}
    response = requests.get("https://api.twitter.com/2/tweets/search/recent", params=params, headers=headers, timeout=30)
    if response.status_code != 200:
        raise Exception(f"X API error {response.status_code}: {response.text}")

    data = response.json().get("data", [])
    rows = []
    for post in data:
        text = post.get("text", "")
        post_id = post.get("id")
        rows.append({
            "Ticker": ticker,
            "Company": company,
            "publishedAt": post.get("created_at"),
            "source": "X/Twitter",
            "platform": "x_api",
            "author": post.get("author_id"),
            "post_id": post_id,
            "title": text[:120],
            "description": text,
            "text": text,
            "content": text,
            "url": f"https://twitter.com/i/web/status/{post_id}" if post_id else "",
            "public_metrics": json.dumps(post.get("public_metrics", {})),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)
    df = df.dropna(subset=["publishedAt"]).copy()
    df["date"] = df["publishedAt"].dt.date
    df["text_for_sentiment"] = df["text"].fillna("")
    return filter_relevant_social_posts(df, ticker=ticker, company=company, min_relevance_score=min_relevance_score, verbose=True)


def get_social_posts_data(
    ticker,
    days_back=7,
    max_results=50,
    provider="demo",
    min_relevance_score=4.0,
    apply_relevance_filter=True,
):
    """
    Get social posts for Mood.
    provider='demo' uses built-in sample posts.
    provider='x_api' uses the X/Twitter recent-search API with X_BEARER_TOKEN.
    provider='auto' uses x_api when a token exists, otherwise demo.
    provider='none' returns an empty DataFrame.
    """
    ticker = resolve_ticker(ticker)
    provider = (provider or "demo").lower().strip()
    if provider == "auto":
        provider = "x_api" if X_BEARER_TOKEN else "demo"
    if provider == "none":
        return pd.DataFrame()

    if provider == "demo":
        df = make_demo_social_posts(ticker, days_back=days_back)
        company = TICKER_COMPANIES.get(ticker, ticker)
        if df.empty:
            return df
        df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)
        df["date"] = df["publishedAt"].dt.date
        df["text_for_sentiment"] = df["text"].fillna("")
        return filter_relevant_social_posts(df, ticker=ticker, company=company, min_relevance_score=min_relevance_score, verbose=True) if apply_relevance_filter else df

    if provider == "x_api":
        return fetch_x_recent_posts(ticker, days_back=days_back, max_results=max_results, min_relevance_score=min_relevance_score)

    raise ValueError("provider must be one of: 'demo', 'x_api', 'auto', 'none'.")


MOOD_PRODUCT_DISCLAIMER = (
    "Mood is a public sentiment analytics tool. It summarizes news/public sentiment variables "
    "and does not provide personalized financial advice. Sentiment signals should be used for "
    "research only and should not be treated as a standalone buy/sell recommendation."
)


def _mood_clip(value, low=0.0, high=100.0):
    try:
        return max(low, min(high, float(value)))
    except Exception:
        return None


def label_mood_score(score):
    """Convert a 0-100 Mood Score into a readable sentiment label."""
    if score is None or pd.isna(score):
        return "Unknown"
    score = float(score)
    if score >= 80:
        return "Very Bullish Sentiment"
    if score >= 65:
        return "Bullish Sentiment"
    if score >= 55:
        return "Slightly Bullish Sentiment"
    if score > 45:
        return "Mixed / Neutral Sentiment"
    if score > 35:
        return "Slightly Bearish Sentiment"
    if score > 20:
        return "Bearish Sentiment"
    return "Very Bearish Sentiment"


def sentiment_signal_from_score(score, no_signal=False):
    """Product-safe signal wording."""
    if no_signal:
        return "No Clear Sentiment Signal"
    if score >= 65:
        return "Bullish Sentiment Signal"
    if score >= 55:
        return "Slightly Bullish Sentiment Signal"
    if score > 45:
        return "Neutral / Mixed Sentiment Signal"
    if score > 35:
        return "Slightly Bearish Sentiment Signal"
    return "Bearish Sentiment Signal"


def sentiment_based_recommendation(score, no_signal=False, confidence_label="Low"):
    """Sentiment-only BUY/HOLD/SELL-style label, not personalized advice."""
    if no_signal:
        return "HOLD / NO CLEAR SENTIMENT EDGE"
    if score >= 65 and confidence_label in ["Medium", "High"]:
        return "SENTIMENT BUY / RESEARCH CANDIDATE"
    if score >= 55:
        return "SENTIMENT HOLD / WATCHLIST"
    if score > 45:
        return "SENTIMENT HOLD / MIXED"
    if score > 35:
        return "SENTIMENT HOLD-TO-SELL / CAUTION"
    return "SENTIMENT SELL / CAUTION"


def compute_sentiment_momentum(daily_sentiment_df):
    """Positive means sentiment improved during the selected window; negative means it worsened."""
    if daily_sentiment_df is None or daily_sentiment_df.empty:
        return 0.0
    df = daily_sentiment_df.copy().sort_values("date")
    df["avg_sentiment"] = pd.to_numeric(df["avg_sentiment"], errors="coerce")
    df = df.dropna(subset=["avg_sentiment"])
    if len(df) < 2:
        return 0.0
    return float(df["avg_sentiment"].iloc[-1] - df["avg_sentiment"].iloc[0])


def compute_evidence_quality(article_count, avg_relevance_score, source_count=None):
    """Score evidence quality from article volume, relevance, and source diversity."""
    article_count = 0 if pd.isna(article_count) else int(article_count)
    avg_relevance_score = 0 if pd.isna(avg_relevance_score) else float(avg_relevance_score)
    source_count = 0 if source_count is None or pd.isna(source_count) else int(source_count)

    points = 0
    if article_count >= 40:
        points += 40
    elif article_count >= 25:
        points += 32
    elif article_count >= 15:
        points += 24
    elif article_count >= 10:
        points += 16
    elif article_count >= 5:
        points += 8

    if avg_relevance_score >= 9:
        points += 40
    elif avg_relevance_score >= 7:
        points += 32
    elif avg_relevance_score >= 6:
        points += 24
    elif avg_relevance_score >= 5:
        points += 16
    elif avg_relevance_score > 0:
        points += 8

    if source_count >= 8:
        points += 20
    elif source_count >= 5:
        points += 15
    elif source_count >= 3:
        points += 10
    elif source_count >= 2:
        points += 5

    if points >= 80:
        label = "Strong"
    elif points >= 60:
        label = "Good"
    elif points >= 35:
        label = "Fair"
    else:
        label = "Poor"
    return int(points), label


def compute_confidence_label(article_count, avg_relevance_score, positive_ratio, negative_ratio, sentiment_volatility, momentum):
    """Evidence confidence, not investment certainty."""
    article_count = 0 if pd.isna(article_count) else int(article_count)
    avg_relevance_score = 0 if pd.isna(avg_relevance_score) else float(avg_relevance_score)
    positive_ratio = 0 if pd.isna(positive_ratio) else float(positive_ratio)
    negative_ratio = 0 if pd.isna(negative_ratio) else float(negative_ratio)
    sentiment_volatility = 0 if pd.isna(sentiment_volatility) else float(sentiment_volatility)
    momentum = 0 if pd.isna(momentum) else float(momentum)

    separation = abs(positive_ratio - negative_ratio)
    points = 0
    if article_count >= 25:
        points += 30
    elif article_count >= 10:
        points += 20
    elif article_count >= 5:
        points += 10

    if avg_relevance_score >= 8:
        points += 25
    elif avg_relevance_score >= 6:
        points += 15
    elif avg_relevance_score >= 5:
        points += 8

    if separation >= 0.40:
        points += 25
    elif separation >= 0.25:
        points += 18
    elif separation >= 0.15:
        points += 10

    if sentiment_volatility <= 0.25:
        points += 10
    elif sentiment_volatility <= 0.45:
        points += 5

    if abs(momentum) >= 0.15:
        points += 10
    elif abs(momentum) >= 0.05:
        points += 5

    if points >= 70:
        label = "High"
    elif points >= 45:
        label = "Medium"
    else:
        label = "Low"
    return int(points), label


def build_mood_sentiment_features(scored_news_df, daily_sentiment_df=None):
    """Build product-level sentiment features from scored articles/posts and daily aggregates.

    v4.2 uses article_weight when available, so weakly relevant or model-disagreement articles
    contribute less to the Mood Score.
    """
    if scored_news_df is None or scored_news_df.empty:
        raise ValueError("No scored articles available.")

    df = scored_news_df.copy()
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    df = df.dropna(subset=["sentiment_score"])
    if df.empty:
        raise ValueError("No valid sentiment scores found.")

    article_count = len(df)
    if "article_weight" in df.columns:
        weights = pd.to_numeric(df["article_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)
    elif "relevance_weight" in df.columns:
        weights = pd.to_numeric(df["relevance_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)
    elif "relevance_score" in df.columns:
        weights = pd.to_numeric(df["relevance_score"], errors="coerce").fillna(5).clip(lower=0.1)
    else:
        weights = pd.Series([1.0] * len(df), index=df.index)

    weighted_item_count = float(weights.sum())
    effective_denom = weighted_item_count if weighted_item_count > 0 else float(article_count)

    positive_count = float(weights[df["sentiment_label"] == "positive"].sum())
    negative_count = float(weights[df["sentiment_label"] == "negative"].sum())
    neutral_count = float(weights[df["sentiment_label"] == "neutral"].sum())

    positive_ratio = positive_count / effective_denom if effective_denom else 0
    negative_ratio = negative_count / effective_denom if effective_denom else 0
    neutral_ratio = neutral_count / effective_denom if effective_denom else 0

    avg_sentiment = float(df["sentiment_score"].mean())
    median_sentiment = float(df["sentiment_score"].median())
    if weighted_item_count > 0:
        weighted_avg_sentiment = float((df["sentiment_score"] * weights).sum() / weighted_item_count)
        sentiment_volatility = float(np.sqrt(((weights * (df["sentiment_score"] - weighted_avg_sentiment) ** 2).sum()) / weighted_item_count)) if article_count > 1 else 0.0
    else:
        weighted_avg_sentiment = avg_sentiment
        sentiment_volatility = float(df["sentiment_score"].std()) if article_count > 1 else 0.0

    if "relevance_score" in df.columns:
        df["relevance_score"] = pd.to_numeric(df["relevance_score"], errors="coerce")
        avg_relevance_score = float(df["relevance_score"].mean())
        min_relevance_score = float(df["relevance_score"].min())
        max_relevance_score = float(df["relevance_score"].max())
    else:
        avg_relevance_score = None
        min_relevance_score = None
        max_relevance_score = None

    avg_article_weight = float(weights.mean()) if len(weights) else None
    model_agreement = df["article_model_agreement"].value_counts().to_dict() if "article_model_agreement" in df.columns else {}
    relevance_mix = df["relevance_label"].value_counts().to_dict() if "relevance_label" in df.columns else {}
    source_count = int(df["source"].dropna().nunique()) if "source" in df.columns else 0
    unique_story_count = int(df["story_cluster_id"].dropna().nunique()) if "story_cluster_id" in df.columns else article_count
    largest_story_cluster_size = int(pd.to_numeric(df["story_cluster_size"], errors="coerce").max()) if "story_cluster_size" in df.columns and len(df) else 1
    coverage_count = int(article_count)
    story_cluster_mix = df["story_cluster_id"].value_counts().head(10).to_dict() if "story_cluster_id" in df.columns else {}
    if "story_cluster_id" in df.columns and "article_weight" in df.columns:
        event_cluster_weight_mix = df.groupby("story_cluster_id")["article_weight"].sum().sort_values(ascending=False).head(10).round(3).to_dict()
        event_cluster_score_mix = {}
        for cid, g in df.groupby("story_cluster_id"):
            wcid = pd.to_numeric(g["article_weight"], errors="coerce").fillna(0.0)
            scid = pd.to_numeric(g["sentiment_score"], errors="coerce").fillna(0.0)
            event_cluster_score_mix[cid] = round(float((scid * wcid).sum() / wcid.sum()), 4) if float(wcid.sum()) > 0 else 0.0
        event_cluster_score_mix = dict(sorted(event_cluster_score_mix.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10])
    else:
        event_cluster_weight_mix = {}
        event_cluster_score_mix = {}
    momentum = float(compute_sentiment_momentum(daily_sentiment_df)) if daily_sentiment_df is not None else 0.0
    daily_points = len(daily_sentiment_df) if daily_sentiment_df is not None else 0

    return {
        "article_count": article_count,
        "coverage_count": coverage_count,
        "unique_story_count": unique_story_count,
        "largest_story_cluster_size": largest_story_cluster_size,
        "story_cluster_mix": story_cluster_mix,
        "event_cluster_weight_mix": event_cluster_weight_mix,
        "event_cluster_score_mix": event_cluster_score_mix,
        "weighted_item_count": round(weighted_item_count, 3),
        "positive_count": round(positive_count, 3),
        "negative_count": round(negative_count, 3),
        "neutral_count": round(neutral_count, 3),
        "positive_ratio": positive_ratio,
        "negative_ratio": negative_ratio,
        "neutral_ratio": neutral_ratio,
        "avg_sentiment": avg_sentiment,
        "weighted_avg_sentiment": weighted_avg_sentiment,
        "median_sentiment": median_sentiment,
        "sentiment_volatility": sentiment_volatility,
        "sentiment_momentum": momentum,
        "daily_points": daily_points,
        "avg_relevance_score": avg_relevance_score,
        "min_relevance_score": min_relevance_score,
        "max_relevance_score": max_relevance_score,
        "avg_article_weight": avg_article_weight,
        "model_agreement_mix": model_agreement,
        "relevance_mix": relevance_mix,
        "source_count": source_count,
    }

def compute_mood_score_from_features(features):
    """Convert sentiment variables into a public-facing 0-100 Mood Score."""
    weighted_avg_sentiment = features.get("weighted_avg_sentiment", 0) or 0
    positive_ratio = features.get("positive_ratio", 0) or 0
    negative_ratio = features.get("negative_ratio", 0) or 0
    sentiment_momentum = features.get("sentiment_momentum", 0) or 0
    sentiment_volatility = features.get("sentiment_volatility", 0) or 0
    avg_relevance_score = features.get("avg_relevance_score", 5) or 5

    sentiment_component = ((weighted_avg_sentiment + 1) / 2) * 100
    ratio_component = 50 + ((positive_ratio - negative_ratio) * 50)
    momentum_component = 50 + (sentiment_momentum * 75)
    relevance_component = 50 + ((avg_relevance_score - 5) * 10)
    volatility_penalty = min(15, sentiment_volatility * 18)

    raw_score = (
        0.45 * sentiment_component
        + 0.30 * ratio_component
        + 0.15 * momentum_component
        + 0.10 * relevance_component
        - volatility_penalty
    )
    return round(_mood_clip(raw_score), 2)


def evaluate_no_signal_rules(features, mood_score, confidence_label, min_articles=10, min_avg_relevance=5.0, min_unique_stories=3):
    """Decide whether the app should show a real signal or say No Clear Signal.

    v4.2.11 adds event-level evidence checks so repeated syndicated coverage of
    one underlying event does not look like many independent signals.
    """
    reasons = []
    article_count = features.get("article_count", 0) or 0
    unique_story_count = features.get("unique_story_count", article_count) or 0
    weighted_item_count = features.get("weighted_item_count", article_count) or 0
    avg_relevance_score = features.get("avg_relevance_score", 0) or 0
    sentiment_volatility = features.get("sentiment_volatility", 0) or 0
    relevance_mix = features.get("relevance_mix", {}) or {}

    if article_count < min_articles:
        reasons.append(f"Only {article_count} relevant articles found; minimum is {min_articles}.")
    if unique_story_count < min_unique_stories:
        reasons.append(f"Only {unique_story_count} unique story cluster(s) found; repeated coverage may be one underlying event.")
    if weighted_item_count < 3:
        reasons.append(f"Weighted evidence count is only {weighted_item_count:.2f}, so article evidence is thin after relevance/model/cluster weighting.")
    if relevance_mix and relevance_mix.get("relevant", 0) == 0:
        reasons.append("All scoreable news is weakly relevant; no full investor-news article was found.")
    if avg_relevance_score and avg_relevance_score < min_avg_relevance:
        reasons.append(f"Average relevance score is {avg_relevance_score:.2f}, below the {min_avg_relevance:.1f} threshold.")
    if 45 <= mood_score <= 55 and confidence_label in ["Low", "Medium"]:
        reasons.append("Mood Score is close to neutral, so public sentiment is mixed.")
    if sentiment_volatility > 0.65:
        reasons.append("Sentiment volatility is high, meaning article sentiment is inconsistent.")

    return len(reasons) > 0, reasons


def make_mood_plain_english_explanation(ticker, mood_summary):
    """Generate product-facing explanation based strictly on sentiment variables."""
    ticker = ticker.upper()
    score = mood_summary["mood_score"]
    label = mood_summary["sentiment_label"]
    signal = mood_summary["sentiment_signal"]
    confidence = mood_summary["confidence_label"]
    evidence = mood_summary["evidence_quality_label"]
    features = mood_summary["features"]
    no_signal = mood_summary["no_signal"]
    reasons = mood_summary.get("no_signal_reasons", [])

    pos = features["positive_ratio"]
    neg = features["negative_ratio"]
    neu = features["neutral_ratio"]
    vol = features["sentiment_volatility"]
    momentum = features["sentiment_momentum"]
    article_count = features["article_count"]
    avg_rel = features.get("avg_relevance_score")

    lines = []
    if no_signal:
        lines.append(
            f"Mood does not detect a clear public sentiment signal for {ticker} in this window. "
            f"The current reading is {label} with a Mood Score of {score}/100, but the signal is not strong enough to treat as meaningful on its own."
        )
        if reasons:
            lines.append("Main reason(s): " + " ".join(reasons))
    else:
        lines.append(
            f"People are demonstrating a {label.lower().replace(' sentiment', '')} attitude toward {ticker} in this window. "
            f"Mood Score is {score}/100, producing a {signal.lower()} with {confidence.lower()} confidence."
        )

    lines.append(
        f"This reading is based on {article_count} relevant articles. "
        f"Positive articles represent {pos:.1%} of the sample, negative articles represent {neg:.1%}, and neutral articles represent {neu:.1%}."
    )

    if avg_rel is not None:
        lines.append(f"The average relevance score is {avg_rel:.2f}, so evidence quality is classified as {evidence.lower()}.")
    else:
        lines.append(f"Evidence quality is classified as {evidence.lower()}.")

    if momentum > 0.05:
        lines.append("Sentiment momentum is improving over the selected window.")
    elif momentum < -0.05:
        lines.append("Sentiment momentum is deteriorating over the selected window.")
    else:
        lines.append("Sentiment momentum is relatively flat over the selected window.")

    if vol > 0.45:
        lines.append("Sentiment volatility is elevated, meaning public/news opinion is mixed or unstable.")
    elif vol < 0.20:
        lines.append("Sentiment volatility is low, meaning articles are relatively consistent in tone.")

    lines.append(
        "This interpretation is based strictly on sentiment variables, not valuation, fundamentals, technical analysis, or your personal financial situation."
    )
    return " ".join(lines)


def extract_top_sentiment_articles(scored_news_df, top_n=5):
    """Return top positive and top negative article tables for the app dashboard."""
    df = scored_news_df.copy()
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")

    display_cols = [
        "publishedAt", "source", "title", "url", "sentiment_score", "sentiment_label",
        "relevance_score", "matched_aliases", "matched_finance_terms",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    sort_cols = ["sentiment_score"] + (["relevance_score"] if "relevance_score" in df.columns else [])

    top_positive = df.sort_values(sort_cols, ascending=[False] * len(sort_cols)).head(top_n)[display_cols].reset_index(drop=True)
    top_negative = df.sort_values(sort_cols, ascending=[True] + ([False] if "relevance_score" in df.columns else [])).head(top_n)[display_cols].reset_index(drop=True)
    return top_positive, top_negative


def build_mood_score_summary(
    ticker,
    scored_news_df,
    daily_sentiment_df=None,
    days_back=None,
    min_articles=10,
    min_avg_relevance=5.0,
    top_n=5,
):
    """Build the complete product-ready Mood Score output for one ticker/time window."""
    ticker = resolve_ticker(ticker)
    features = build_mood_sentiment_features(scored_news_df, daily_sentiment_df)
    mood_score = compute_mood_score_from_features(features)

    # Use unique story/event count for evidence quality/confidence so repeated syndicated
    # coverage does not look like many independent articles.
    evidence_item_count = max(
        float(features.get("unique_story_count", 0) or 0),
        float(features.get("weighted_item_count", 0) or 0),
    )

    evidence_quality_score, evidence_quality_label = compute_evidence_quality(
        article_count=evidence_item_count,
        avg_relevance_score=features.get("avg_relevance_score"),
        source_count=features.get("source_count"),
    )

    confidence_score, confidence_label = compute_confidence_label(
        article_count=evidence_item_count,
        avg_relevance_score=features.get("avg_relevance_score"),
        positive_ratio=features["positive_ratio"],
        negative_ratio=features["negative_ratio"],
        sentiment_volatility=features["sentiment_volatility"],
        momentum=features["sentiment_momentum"],
    )

    no_signal, no_signal_reasons = evaluate_no_signal_rules(
        features=features,
        mood_score=mood_score,
        confidence_label=confidence_label,
        min_articles=min_articles,
        min_avg_relevance=min_avg_relevance,
    )

    sentiment_label = label_mood_score(mood_score)
    sentiment_signal = sentiment_signal_from_score(mood_score, no_signal=no_signal)
    recommendation = sentiment_based_recommendation(mood_score, no_signal=no_signal, confidence_label=confidence_label)
    top_positive, top_negative = extract_top_sentiment_articles(scored_news_df, top_n=top_n)

    summary = {
        "ticker": ticker,
        "company": TICKER_COMPANIES.get(ticker, ticker),
        "time_window_days": days_back,
        "mood_score": mood_score,
        "sentiment_label": sentiment_label,
        "sentiment_signal": sentiment_signal,
        "sentiment_based_recommendation": recommendation,
        "confidence_score": confidence_score,
        "confidence_label": confidence_label,
        "evidence_quality_score": evidence_quality_score,
        "evidence_quality_label": evidence_quality_label,
        "no_signal": no_signal,
        "no_signal_reasons": no_signal_reasons,
        "features": features,
        "disclaimer": MOOD_PRODUCT_DISCLAIMER,
    }
    summary["plain_english_explanation"] = make_mood_plain_english_explanation(ticker, summary)

    return {
        "summary": summary,
        "daily_sentiment_df": daily_sentiment_df,
        "scored_news_df": scored_news_df,
        "top_positive_articles": top_positive,
        "top_negative_articles": top_negative,
    }

# -----------------------------
# Multi-source public sentiment engine
# -----------------------------


def _empty_source_features(source_name):
    return {
        "source_name": source_name,
        "article_count": 0,
        "item_count": 0,
        "positive_count": 0,
        "negative_count": 0,
        "neutral_count": 0,
        "positive_ratio": 0.0,
        "negative_ratio": 0.0,
        "neutral_ratio": 0.0,
        "avg_sentiment": 0.0,
        "weighted_avg_sentiment": 0.0,
        "median_sentiment": 0.0,
        "sentiment_volatility": 0.0,
        "sentiment_momentum": 0.0,
        "daily_points": 0,
        "avg_relevance_score": None,
        "source_count": 0,
        "mood_score": None,
        "source_weight": 0.0,
    }


def build_source_features(scored_df, daily_df=None, source_name="news"):
    """Build source-specific features and score for news or social posts."""
    if scored_df is None or scored_df.empty:
        return _empty_source_features(source_name)
    features = build_mood_sentiment_features(scored_df, daily_df)
    features["source_name"] = source_name
    features["item_count"] = features.get("article_count", 0)
    if source_name == "news":
        features["effective_item_count"] = max(
            float(features.get("unique_story_count", 0) or 0),
            float(features.get("weighted_item_count", 0) or 0),
        )
    else:
        features["effective_item_count"] = features.get("weighted_item_count", features.get("article_count", 0))
    features["mood_score"] = compute_mood_score_from_features(features)
    features["source_weight"] = compute_source_weight(features, source_name=source_name)
    return features


def compute_source_weight(features, source_name="news"):
    """Compute how much a source should influence the combined Mood Score."""
    raw_item_count = features.get("item_count", features.get("article_count", 0)) or 0
    item_count = features.get("effective_item_count", raw_item_count) or raw_item_count
    avg_relevance = features.get("avg_relevance_score", 5) or 5
    volatility = features.get("sentiment_volatility", 0) or 0

    if item_count <= 0:
        return 0.0

    # Source-specific volume caps: social can have more items; news gets value from fewer high-quality articles.
    strong_count = 25 if source_name == "news" else 100
    count_component = min(1.0, item_count / strong_count)
    relevance_component = _mood_clip((avg_relevance - 4) / 6, 0, 1) if avg_relevance is not None else 0.5
    consistency_component = _mood_clip(1 - (volatility / 0.8), 0, 1)

    weight = 0.55 * count_component + 0.30 * relevance_component + 0.15 * consistency_component

    # Keep weak but non-empty sources from overpowering stronger sources.
    if item_count < 5:
        weight *= 0.35
    elif item_count < 10:
        weight *= 0.60

    return round(float(_mood_clip(weight, 0, 1)), 4)


def combine_source_scores(source_features):
    """Combine available source scores into one overall public Mood Score."""
    usable = []
    for source_name, features in source_features.items():
        score = features.get("mood_score")
        weight = features.get("source_weight", 0) or 0
        if score is not None and weight > 0:
            usable.append((source_name, float(score), float(weight)))

    if not usable:
        return None, {}

    total_weight = sum(w for _, _, w in usable)
    combined_score = sum(score * weight for _, score, weight in usable) / total_weight
    weights = {source: round(weight / total_weight, 4) for source, _, weight in usable}
    return round(_mood_clip(combined_score), 2), weights


def determine_source_agreement(news_score=None, social_score=None):
    """Describe whether news and social sentiment agree or diverge."""
    if news_score is None and social_score is None:
        return "No sources available"
    if news_score is None:
        return "Social-led signal"
    if social_score is None:
        return "News-led signal"

    def bucket(score):
        if score >= 55:
            return "bullish"
        if score <= 45:
            return "bearish"
        return "neutral"

    nb, sb = bucket(news_score), bucket(social_score)
    if nb == sb:
        return f"Aligned {nb}"
    if "neutral" in [nb, sb]:
        return "Partial disagreement / one source neutral"
    return "Source disagreement"


def evaluate_multisource_no_signal(source_features, combined_score, confidence_label, min_total_items=10, min_active_sources=1):
    """No-signal rules across news + social."""
    reasons = []
    total_items = sum((f.get("effective_item_count", f.get("item_count", f.get("article_count", 0))) or 0) for f in source_features.values())
    active_sources = sum(1 for f in source_features.values() if (f.get("item_count", f.get("article_count", 0)) or 0) > 0)
    total_weight = sum((f.get("source_weight", 0) or 0) for f in source_features.values())

    if combined_score is None:
        reasons.append("No usable news or social sentiment data was available.")
    if total_items < min_total_items:
        reasons.append(f"Only {total_items} relevant public-sentiment items found; minimum is {min_total_items}.")
    if active_sources < min_active_sources:
        reasons.append(f"Only {active_sources} active source(s) available; minimum is {min_active_sources}.")
    if total_weight < 0.25:
        reasons.append("Available sources are too weak to support a reliable sentiment signal.")
    if combined_score is not None and 45 <= combined_score <= 55 and confidence_label in ["Low", "Medium"]:
        reasons.append("Combined Mood Score is close to neutral, so public sentiment is mixed.")

    return len(reasons) > 0, reasons


def compute_multisource_confidence(source_features, source_agreement, combined_score):
    """Compute confidence from volume, source weights, and source agreement."""
    total_items = sum((f.get("effective_item_count", f.get("item_count", f.get("article_count", 0))) or 0) for f in source_features.values())
    active_sources = sum(1 for f in source_features.values() if (f.get("item_count", f.get("article_count", 0)) or 0) > 0)
    total_weight = sum((f.get("source_weight", 0) or 0) for f in source_features.values())

    points = 0
    if total_items >= 100:
        points += 30
    elif total_items >= 40:
        points += 24
    elif total_items >= 20:
        points += 16
    elif total_items >= 10:
        points += 10
    elif total_items >= 5:
        points += 5

    if active_sources >= 2:
        points += 20
    elif active_sources == 1:
        points += 8

    points += int(min(30, total_weight * 25))

    if source_agreement.startswith("Aligned"):
        points += 20
    elif "led" in source_agreement:
        points += 8
    elif "disagreement" in source_agreement:
        points -= 10

    if combined_score is not None and (combined_score >= 65 or combined_score <= 35):
        points += 10
    elif combined_score is not None and 45 <= combined_score <= 55:
        points -= 5

    points = int(_mood_clip(points, 0, 100))
    if points >= 70:
        label = "High"
    elif points >= 45:
        label = "Medium"
    else:
        label = "Low"
    return points, label


def compute_multisource_evidence_quality(source_features):
    """Score evidence quality across news and social."""
    total_items = sum((f.get("effective_item_count", f.get("item_count", f.get("article_count", 0))) or 0) for f in source_features.values())
    active_sources = sum(1 for f in source_features.values() if (f.get("item_count", f.get("article_count", 0)) or 0) > 0)
    weights = [f.get("source_weight", 0) or 0 for f in source_features.values()]
    avg_weight = float(np.mean(weights)) if weights else 0

    points = 0
    if total_items >= 100:
        points += 45
    elif total_items >= 40:
        points += 35
    elif total_items >= 20:
        points += 25
    elif total_items >= 10:
        points += 15
    elif total_items >= 5:
        points += 8

    if active_sources >= 2:
        points += 25
    elif active_sources == 1:
        points += 10

    points += int(avg_weight * 30)
    points = int(_mood_clip(points, 0, 100))

    if points >= 80:
        label = "Strong"
    elif points >= 60:
        label = "Good"
    elif points >= 35:
        label = "Fair"
    else:
        label = "Poor"
    return points, label


def extract_top_items(scored_df, top_n=5, item_type="articles"):
    """Return top positive and negative items for either news articles or social posts."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df = scored_df.copy()
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    display_cols = [
        "publishedAt", "source", "platform", "author", "title", "text", "url", "sentiment_score",
        "sentiment_label", "article_sentiment_strength", "article_model_agreement", "article_weight", "relevance_label", "include_in_score", "article_type", "relevance_score", "matched_aliases", "matched_finance_terms",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    sort_cols = ["sentiment_score"] + (["relevance_score"] if "relevance_score" in df.columns else [])
    top_positive = df.sort_values(sort_cols, ascending=[False] * len(sort_cols)).head(top_n)[display_cols].reset_index(drop=True)
    top_negative = df.sort_values(sort_cols, ascending=[True] + ([False] if "relevance_score" in df.columns else [])).head(top_n)[display_cols].reset_index(drop=True)
    return top_positive, top_negative


def make_multisource_explanation(ticker, summary):
    """Plain-English explanation using news + social sentiment variables only."""
    ticker = ticker.upper()
    score = summary.get("mood_score")
    label = summary.get("sentiment_label")
    signal = summary.get("sentiment_signal")
    confidence = summary.get("confidence_label")
    evidence = summary.get("evidence_quality_label")
    source_agreement = summary.get("source_agreement")
    no_signal = summary.get("no_signal")
    reasons = summary.get("no_signal_reasons", [])
    sf = summary.get("source_features", {})
    news = sf.get("news", {})
    social = sf.get("social", {})
    weights = summary.get("source_weights", {})

    news_count = news.get("item_count", news.get("article_count", 0)) or 0
    social_count = social.get("item_count", social.get("article_count", 0)) or 0
    news_score = news.get("mood_score")
    social_score = social.get("mood_score")

    lines = []
    if no_signal:
        lines.append(
            f"Mood does not detect a clear public sentiment signal for {ticker}. "
            f"The combined Mood Score is {score}/100 ({label}), but the evidence is not strong enough for a meaningful sentiment signal."
        )
        if reasons:
            lines.append("Main reason(s): " + " ".join(reasons))
    else:
        lines.append(
            f"Public sentiment toward {ticker} is classified as {label.lower().replace(' sentiment', '')}. "
            f"The combined Mood Score is {score}/100, producing a {signal.lower()} with {confidence.lower()} confidence."
        )

    lines.append(
        f"Mood used {news_count} relevant news article(s) and {social_count} relevant social post(s) in this window. "
        f"Source agreement is classified as: {source_agreement}."
    )

    if news_score is not None:
        lines.append(f"News Mood Score is {news_score}/100 with weight {weights.get('news', 0):.0%} in the combined score.")
    else:
        lines.append("News sentiment was unavailable or too weak in this window.")

    if social_score is not None:
        lines.append(f"Social Mood Score is {social_score}/100 with weight {weights.get('social', 0):.0%} in the combined score.")
    else:
        lines.append("Social sentiment was unavailable or too weak in this window.")

    if source_agreement == "Source disagreement":
        lines.append("Because news and social sentiment point in different directions, Mood treats the signal with extra caution.")
    elif source_agreement.startswith("Aligned"):
        lines.append("Because news and social sentiment are aligned, the signal is more internally consistent.")
    elif "led" in source_agreement:
        lines.append("The signal is mainly driven by one source because the other source had limited usable evidence.")

    lines.append(
        f"Evidence quality is classified as {evidence.lower()}. This interpretation is based strictly on public sentiment variables, not valuation, fundamentals, technical analysis, or your personal financial situation."
    )
    return " ".join(lines)


def build_multisource_mood_summary(
    ticker,
    scored_news_df=None,
    scored_social_df=None,
    daily_news_df=None,
    daily_social_df=None,
    days_back=None,
    min_total_items=10,
    min_active_sources=1,
    top_n=5,
    source_errors=None,
):
    """Build product-ready Mood output from news + social sentiment."""
    ticker = resolve_ticker(ticker)
    source_errors = source_errors or {}

    news_features = build_source_features(scored_news_df, daily_news_df, source_name="news")
    social_features = build_source_features(scored_social_df, daily_social_df, source_name="social")
    source_features = {"news": news_features, "social": social_features}

    combined_score, normalized_weights = combine_source_scores(source_features)
    news_score = news_features.get("mood_score")
    social_score = social_features.get("mood_score")
    source_agreement = determine_source_agreement(news_score, social_score)

    confidence_score, confidence_label = compute_multisource_confidence(source_features, source_agreement, combined_score)
    evidence_quality_score, evidence_quality_label = compute_multisource_evidence_quality(source_features)
    no_signal, no_signal_reasons = evaluate_multisource_no_signal(
        source_features,
        combined_score,
        confidence_label,
        min_total_items=min_total_items,
        min_active_sources=min_active_sources,
    )
    for src, err in source_errors.items():
        if err:
            no_signal_reasons.append(f"{src} source warning: {err}")

    sentiment_label = label_mood_score(combined_score) if combined_score is not None else "Unknown"
    sentiment_signal = sentiment_signal_from_score(combined_score or 50, no_signal=no_signal)
    recommendation = sentiment_based_recommendation(combined_score or 50, no_signal=no_signal, confidence_label=confidence_label)

    top_positive_news, top_negative_news = extract_top_items(scored_news_df, top_n=top_n, item_type="news")
    top_positive_social, top_negative_social = extract_top_items(scored_social_df, top_n=top_n, item_type="social")

    summary = {
        "ticker": ticker,
        "company": TICKER_COMPANIES.get(ticker, ticker),
        "time_window_days": days_back,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mood_score": combined_score,
        "sentiment_label": sentiment_label,
        "sentiment_signal": sentiment_signal,
        "sentiment_based_recommendation": recommendation,
        "confidence_score": confidence_score,
        "confidence_label": confidence_label,
        "evidence_quality_score": evidence_quality_score,
        "evidence_quality_label": evidence_quality_label,
        "source_agreement": source_agreement,
        "source_weights": normalized_weights,
        "source_features": source_features,
        "source_errors": source_errors,
        "no_signal": no_signal,
        "no_signal_reasons": no_signal_reasons,
        "disclaimer": MOOD_PRODUCT_DISCLAIMER,
    }
    summary["plain_english_explanation"] = make_multisource_explanation(ticker, summary)

    return {
        "summary": summary,
        "scored_news_df": scored_news_df if scored_news_df is not None else pd.DataFrame(),
        "scored_social_df": scored_social_df if scored_social_df is not None else pd.DataFrame(),
        "daily_news_df": daily_news_df if daily_news_df is not None else pd.DataFrame(),
        "daily_social_df": daily_social_df if daily_social_df is not None else pd.DataFrame(),
        "top_positive_news": top_positive_news,
        "top_negative_news": top_negative_news,
        "top_positive_social": top_positive_social,
        "top_negative_social": top_negative_social,
    }



# -----------------------------
# Cache, artifacts, display, and charts
# -----------------------------


def make_json_safe(obj):
    """Convert numpy/pandas types into JSON-safe Python types."""
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(make_json_safe(v) for v in obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.Series):
        return make_json_safe(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def get_multisource_cache_folder(ticker, days_back, source_mode="news_social"):
    ticker = resolve_ticker(ticker)
    prefix = f"{ticker}_multisource_{source_mode}_{days_back}d_"
    if not os.path.exists(MULTISOURCE_ARTIFACT_DIR):
        return None
    candidates = []
    for name in os.listdir(MULTISOURCE_ARTIFACT_DIR):
        path = os.path.join(MULTISOURCE_ARTIFACT_DIR, name)
        if os.path.isdir(path) and name.startswith(prefix):
            candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def load_multisource_mood_artifacts(run_folder, max_age_hours=None):
    """Load a cached multi-source Mood report from artifacts."""
    if not run_folder or not os.path.exists(run_folder):
        return None
    if max_age_hours is not None:
        age_hours = (time.time() - os.path.getmtime(run_folder)) / 3600
        if age_hours > float(max_age_hours):
            return None

    def read_csv_if_exists(filename):
        path = os.path.join(run_folder, filename)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    summary_path = os.path.join(run_folder, "summary.json")
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    ticker = summary.get("ticker", "UNKNOWN")
    output = {
        "summary": summary,
        "scored_news_df": read_csv_if_exists(f"{ticker}_scored_news.csv"),
        "scored_social_df": read_csv_if_exists(f"{ticker}_scored_social.csv"),
        "daily_news_df": read_csv_if_exists(f"{ticker}_daily_news.csv"),
        "daily_social_df": read_csv_if_exists(f"{ticker}_daily_social.csv"),
        "top_positive_news": read_csv_if_exists(f"{ticker}_top_positive_news.csv"),
        "top_negative_news": read_csv_if_exists(f"{ticker}_top_negative_news.csv"),
        "top_positive_social": read_csv_if_exists(f"{ticker}_top_positive_social.csv"),
        "top_negative_social": read_csv_if_exists(f"{ticker}_top_negative_social.csv"),
        "artifact_paths": {"run_folder": run_folder},
        "loaded_from_cache": True,
    }
    return output


def save_multisource_mood_artifacts(ticker, output, source_mode="news_social", artifact_dir=MULTISOURCE_ARTIFACT_DIR):
    """Save dashboard evidence for one multi-source Mood run."""
    ticker = resolve_ticker(ticker)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    days_back = output["summary"].get("time_window_days")
    run_id = f"{ticker}_multisource_{source_mode}_{days_back}d_{timestamp}"
    run_folder = os.path.join(artifact_dir, run_id)
    os.makedirs(run_folder, exist_ok=True)

    paths = {"run_folder": run_folder}
    summary_path = os.path.join(run_folder, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(output["summary"]), f, indent=4)
    paths["summary_path"] = summary_path

    table_map = {
        "scored_news_df": f"{ticker}_scored_news.csv",
        "scored_social_df": f"{ticker}_scored_social.csv",
        "daily_news_df": f"{ticker}_daily_news.csv",
        "daily_social_df": f"{ticker}_daily_social.csv",
        "top_positive_news": f"{ticker}_top_positive_news.csv",
        "top_negative_news": f"{ticker}_top_negative_news.csv",
        "top_positive_social": f"{ticker}_top_positive_social.csv",
        "top_negative_social": f"{ticker}_top_negative_social.csv",
    }
    for key, filename in table_map.items():
        df = output.get(key)
        path = os.path.join(run_folder, filename)
        if isinstance(df, pd.DataFrame):
            df.to_csv(path, index=False)
        else:
            pd.DataFrame().to_csv(path, index=False)
        paths[key + "_path"] = path

    explanation_path = os.path.join(run_folder, f"{ticker}_multisource_explanation.md")
    with open(explanation_path, "w", encoding="utf-8") as f:
        s = output["summary"]
        f.write(f"# Mood Multi-Source Sentiment Explanation — {ticker}\n\n")
        f.write(f"**Mood Score:** {s.get('mood_score')}/100\n\n")
        f.write(f"**Signal:** {s.get('sentiment_signal')}\n\n")
        f.write(f"**Sentiment-Based Recommendation:** {s.get('sentiment_based_recommendation')}\n\n")
        f.write(f"**Source Agreement:** {s.get('source_agreement')}\n\n")
        f.write(s.get("plain_english_explanation", ""))
        f.write("\n\n---\n\n")
        f.write(s.get("disclaimer", MOOD_PRODUCT_DISCLAIMER))
    paths["explanation_path"] = explanation_path
    return paths


def print_multisource_summary(output):
    """Print compact summary."""
    s = output["summary"]
    sf = s.get("source_features", {})
    news = sf.get("news", {})
    social = sf.get("social", {})

    print("\n--- MOOD MULTI-SOURCE PUBLIC SENTIMENT DASHBOARD ---")
    print(f"Ticker: {s.get('ticker')} ({s.get('company')})")
    print(f"Mood Score: {s.get('mood_score')}/100")
    print(f"Sentiment Label: {s.get('sentiment_label')}")
    print(f"Signal: {s.get('sentiment_signal')}")
    print(f"Sentiment-Based Recommendation: {s.get('sentiment_based_recommendation')}")
    print(f"Confidence: {s.get('confidence_label')} ({s.get('confidence_score')}/100)")
    print(f"Evidence Quality: {s.get('evidence_quality_label')} ({s.get('evidence_quality_score')}/100)")
    print(f"Source Agreement: {s.get('source_agreement')}")
    print(f"Source Weights: {s.get('source_weights')}")
    print(f"No Signal: {s.get('no_signal')}")
    if s.get("no_signal_reasons"):
        print("No Signal / Warning Reasons:")
        for reason in s.get("no_signal_reasons", []):
            print(f"- {reason}")

    print("\nSource Breakdown:")
    print(f"- News: score={news.get('mood_score')}, items={news.get('item_count', news.get('article_count', 0))}, weight={news.get('source_weight')}")
    print(f"- Social: score={social.get('mood_score')}, items={social.get('item_count', social.get('article_count', 0))}, weight={social.get('source_weight')}")

    print("\nPlain-English Explanation:")
    print(s.get("plain_english_explanation"))
    print("\nDisclaimer:")
    print(s.get("disclaimer"))


def plot_multisource_trends(output):
    """Plot average sentiment and item volume for news/social."""
    daily_frames = []
    for source_name, key in [("News", "daily_news_df"), ("Social", "daily_social_df")]:
        df = output.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty:
            temp = df.copy()
            temp["source"] = source_name
            temp["date"] = pd.to_datetime(temp["date"])
            daily_frames.append(temp)
    if not daily_frames:
        print("No daily trend data available to plot.")
        return

    trend = pd.concat(daily_frames, ignore_index=True)
    plt.figure(figsize=(10, 4))
    for source_name, group in trend.groupby("source"):
        plt.plot(group["date"], group["avg_sentiment"], marker="o", label=source_name)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.title(f"Mood Multi-Source Sentiment Trend — {output['summary']['ticker']}")
    plt.xlabel("Date")
    plt.ylabel("Average VADER Sentiment")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    pivot = trend.pivot_table(index="date", columns="source", values="item_count", aggfunc="sum").fillna(0)
    pivot.plot(kind="bar", figsize=(10, 4))
    plt.title(f"Relevant Public Sentiment Volume — {output['summary']['ticker']}")
    plt.xlabel("Date")
    plt.ylabel("Relevant Items")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def display_multisource_dashboard(output, show_charts=True):
    """Display dashboard tables/charts in Colab."""
    print_multisource_summary(output)
    if show_charts:
        plot_multisource_trends(output)

    print("\n--- Daily News Sentiment ---")
    print(output.get("daily_news_df", pd.DataFrame()).to_string(index=False))
    print("\n--- Daily Social Sentiment ---")
    print(output.get("daily_social_df", pd.DataFrame()).to_string(index=False))
    print("\n--- Top Positive News Articles ---")
    print(output.get("top_positive_news", pd.DataFrame()).to_string(index=False))
    print("\n--- Top Negative News Articles ---")
    print(output.get("top_negative_news", pd.DataFrame()).to_string(index=False))
    print("\n--- Top Positive Social Posts ---")
    print(output.get("top_positive_social", pd.DataFrame()).to_string(index=False))
    print("\n--- Top Negative Social Posts ---")
    print(output.get("top_negative_social", pd.DataFrame()).to_string(index=False))



# -----------------------------
# Main app workflow functions
# -----------------------------


def run_multisource_mood_score(
    stock,
    days_back=7,
    include_news=True,
    include_social=True,
    news_page_size=100,
    social_max_results=50,
    social_provider="demo",
    min_news_relevance_score=5.0,
    min_social_relevance_score=4.0,
    min_total_items=10,
    min_active_sources=1,
    top_n=5,
    allow_partial_sources=True,
    use_cache=True,
    cache_max_age_hours=6,
    save_outputs=True,
    show_dashboard=True,
    show_charts=True,
):
    """
    Multi-source Mood workflow:
    stock/ticker -> news + tweets/social -> finance-specific article ensemble + VADER social sentiment -> combined 0-100 Mood Score -> dashboard.
    """
    ticker = resolve_ticker(stock)
    source_mode = f"{'news' if include_news else 'none'}_{'social' if include_social else 'none'}_{social_provider}"

    if use_cache:
        cached_folder = get_multisource_cache_folder(ticker, days_back, source_mode=source_mode)
        cached_output = load_multisource_mood_artifacts(cached_folder, max_age_hours=cache_max_age_hours)
        if cached_output is not None:
            print(f"Loaded cached Mood report for {ticker}: {cached_folder}")
            if show_dashboard:
                display_multisource_dashboard(cached_output, show_charts=show_charts)
            return cached_output

    print("=" * 80)
    print(f"Mood Multi-Source Sentiment Score: {ticker} | last {days_back} day(s)")
    print(f"Sources: news={include_news}, social={include_social} ({social_provider})")
    print("=" * 80)

    source_errors = {}
    scored_news_df = pd.DataFrame()
    scored_social_df = pd.DataFrame()
    daily_news_df = pd.DataFrame()
    daily_social_df = pd.DataFrame()

    if include_news:
        try:
            news_df = get_news_data(
                ticker=ticker,
                days_back=days_back,
                page_size=news_page_size,
                min_relevance_score=min_news_relevance_score,
                apply_relevance_filter=True,
            )
            scored_news_df = score_news_sentiment(news_df)
            daily_news_df = aggregate_daily_sentiment(scored_news_df, count_label="article_count")
        except Exception as e:
            source_errors["news"] = str(e)
            print(f"News source warning for {ticker}: {e}")
            if not allow_partial_sources:
                raise

    if include_social:
        try:
            social_df = get_social_posts_data(
                ticker=ticker,
                days_back=days_back,
                max_results=social_max_results,
                provider=social_provider,
                min_relevance_score=min_social_relevance_score,
                apply_relevance_filter=True,
            )
            scored_social_df = score_social_sentiment(social_df)
            daily_social_df = aggregate_daily_sentiment(scored_social_df, count_label="post_count")
        except Exception as e:
            source_errors["social"] = str(e)
            print(f"Social source warning for {ticker}: {e}")
            if not allow_partial_sources:
                raise

    if scored_news_df.empty and scored_social_df.empty:
        raise ValueError(f"No usable news or social sentiment data found for {ticker}. Source errors: {source_errors}")

    output = build_multisource_mood_summary(
        ticker=ticker,
        scored_news_df=scored_news_df,
        scored_social_df=scored_social_df,
        daily_news_df=daily_news_df,
        daily_social_df=daily_social_df,
        days_back=days_back,
        min_total_items=min_total_items,
        min_active_sources=min_active_sources,
        top_n=top_n,
        source_errors=source_errors,
    )

    if save_outputs:
        output["artifact_paths"] = save_multisource_mood_artifacts(ticker, output, source_mode=source_mode)

    if show_dashboard:
        display_multisource_dashboard(output, show_charts=show_charts)

    return output


def run_multisource_watchlist(
    stocks,
    days_back=7,
    include_news=True,
    include_social=True,
    news_page_size=100,
    social_max_results=50,
    social_provider="demo",
    min_news_relevance_score=5.0,
    min_social_relevance_score=4.0,
    min_total_items=10,
    min_active_sources=1,
    top_n=5,
    allow_partial_sources=True,
    use_cache=True,
    cache_max_age_hours=6,
    save_outputs=True,
    pause_seconds=1.0,
):
    """Run multi-source Mood Score for a list of tickers/company names."""
    outputs = {}
    rows = []

    for stock in stocks:
        try:
            ticker = resolve_ticker(stock)
            output = run_multisource_mood_score(
                stock=ticker,
                days_back=days_back,
                include_news=include_news,
                include_social=include_social,
                news_page_size=news_page_size,
                social_max_results=social_max_results,
                social_provider=social_provider,
                min_news_relevance_score=min_news_relevance_score,
                min_social_relevance_score=min_social_relevance_score,
                min_total_items=min_total_items,
                min_active_sources=min_active_sources,
                top_n=top_n,
                allow_partial_sources=allow_partial_sources,
                use_cache=use_cache,
                cache_max_age_hours=cache_max_age_hours,
                save_outputs=save_outputs,
                show_dashboard=False,
                show_charts=False,
            )
            outputs[ticker] = output
            s = output["summary"]
            news_f = s.get("source_features", {}).get("news", {})
            social_f = s.get("source_features", {}).get("social", {})
            rows.append({
                "ticker": ticker,
                "company": s.get("company"),
                "mood_score": s.get("mood_score"),
                "sentiment_label": s.get("sentiment_label"),
                "signal": s.get("sentiment_signal"),
                "recommendation": s.get("sentiment_based_recommendation"),
                "confidence": s.get("confidence_label"),
                "evidence_quality": s.get("evidence_quality_label"),
                "source_agreement": s.get("source_agreement"),
                "source_weights": s.get("source_weights"),
                "no_signal": s.get("no_signal"),
                "news_items": news_f.get("item_count", news_f.get("article_count", 0)),
                "social_items": social_f.get("item_count", social_f.get("article_count", 0)),
                "news_score": news_f.get("mood_score"),
                "social_score": social_f.get("mood_score"),
            })
            time.sleep(float(pause_seconds))
        except Exception as e:
            print(f"Multi-source Mood failed for {stock}: {e}")
            key = str(stock).upper()
            outputs[key] = {"error": str(e)}
            rows.append({"ticker": key, "error": str(e)})

    summary_table = pd.DataFrame(rows)
    if not summary_table.empty and "mood_score" in summary_table.columns:
        summary_table = summary_table.sort_values("mood_score", ascending=False, na_position="last").reset_index(drop=True)

    print("\n--- MOOD MULTI-SOURCE WATCHLIST SUMMARY ---")
    print(summary_table.to_string(index=False))
    return {"summary_table": summary_table, "outputs": outputs}
