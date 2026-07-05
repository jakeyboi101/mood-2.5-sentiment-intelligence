# Mood: AI Public Sentiment Intelligence for Stocks

Mood is an AI-assisted public sentiment intelligence platform for equities. It retrieves financial news, filters articles for investor relevance, scores sentiment, clusters related events, and produces frontend-ready JSON reports for stock-level sentiment analysis.

This repository is a portfolio-ready version of the Mood v4.2.x prototype. It is designed to demonstrate applied AI engineering skills across NLP, financial text processing, relevance classification, model evaluation, API-ready reporting, and production-style project organization.

> **Disclaimer:** Mood is a research and portfolio project. It is not financial advice, an investment recommendation, or a trading system.

## Why I built it

Markets react not only to fundamentals but also to public narratives, analyst commentary, product news, regulation, competitive threats, and investor sentiment. Mood explores whether public text can be transformed into a structured, auditable signal for short-term market research.

The project began as a thesis/prototype and is being refactored into a production-style AI application.

## Current features

- NewsAPI-based financial news retrieval
- Article cleaning and deduplication
- Financial relevance filtering for stock-specific news
- Shadow-mode relevance classifier with target relevance and financial materiality diagnostics
- Hard-noise filters for consent pages, shopping/listicle noise, media-download false positives, and unrelated ticker mentions
- Finance-specific sentiment ensemble using DistilRoBERTa and Prosus FinBERT when optional model dependencies are available
- VADER fallback/debug sentiment scoring
- Event clustering and article weighting
- Mood Score generation
- Frontend-ready JSON report adapter
- Offline regression tests for known relevance failure modes

## Architecture

```text
NewsAPI / public text
        ↓
cleaning + deduplication
        ↓
legacy relevance rules + shadow relevance classifier
        ↓
event clustering
        ↓
article sentiment scoring
        ↓
article weighting + aggregation
        ↓
Mood Score + frontend-ready JSON
```

The most important engineering upgrade in this version is the **shadow-mode relevance classifier**. The original rule-based relevance logic still controls production output, while the classifier runs beside it and produces diagnostic fields. This allows safe comparison before replacing legacy logic.

## Relevance classifier

The classifier outputs:

- `classifier_target_relevance_score`
- `classifier_financial_materiality_score`
- `classifier_article_category`
- `classifier_include_decision`
- `classifier_relevance_weight`
- `classifier_reason`
- `classifier_diagnostic_flags`
- `classifier_disagrees_with_current`

Example categories:

- `material_investor_news`
- `earnings_or_analyst_news`
- `regulation_or_legal_risk`
- `strategic_business_update`
- `weak_product_update`
- `competitor_or_industry_comparison`
- `shopping_or_consumer_listicle`
- `media_release_or_download_noise`
- `consent_or_cookie_page_noise`
- `unrelated_or_casual_mention`
- `uncertain_borderline`

## Example relevance decisions

| Example title | Expected decision | Category |
|---|---|---|
| `London 1994 1080p AMZN WEB-DL H264-Cinefeel` | exclude | media_release_or_download_noise |
| `We Know What Every Disney Adult Will Be Buying From Amazon This Weekend` | exclude | shopping_or_consumer_listicle |
| `Amazon quietly updated 2023's Fire HD 10 tablet with 4GB of RAM` | reduced | weak_product_update |
| `Amazon Leo Is Ready to Begin Limited Internet Service Later This Year` | reduced | strategic_business_update |
| `Amazon shares rise after AWS revenue beats expectations` | full | earnings_or_analyst_news |

## Tech stack

- Python
- Pandas / NumPy
- NewsAPI
- NLTK VADER
- Hugging Face Transformers
- DistilRoBERTa financial sentiment model
- Prosus FinBERT
- pytest
- JSON/CSV report outputs

## Project structure

```text
mood-sentiment-intelligence/
  mood/
    mood_engine.py          # Core retrieval, relevance, sentiment, clustering, scoring
    report_adapter.py       # Frontend-friendly report contract
    mood_v4_api.py          # Public backend API wrapper
  scripts/
    run_mood.py             # CLI runner
  tests/
    test_relevance_classifier.py
    test_package_contract.py
  examples/
    sample_AMZN_report.json
    sample_relevance_cases.csv
  notebooks/
    Mood_v4_2_13_relevance_classifier_shadow.ipynb
  .env.example
  requirements.txt
  README.md
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a private `.env` file from the example:

```bash
cp .env.example .env
```

Then add your real NewsAPI key locally:

```env
NEWS_API_KEY=your_real_newsapi_key_here
```

Do not commit `.env` to GitHub.

## Run tests

```bash
pytest
```

The tests are offline-safe and check known relevance failure modes.

## Run Mood locally

With live NewsAPI news:

```bash
python scripts/run_mood.py --ticker AMZN --days-back 7 --news-page-size 25
```

Without live news/API key:

```bash
python scripts/run_mood.py --ticker AMZN --no-news --include-social
```

Generated reports are saved to `outputs/`, which is ignored by Git.

## Example output

A safe illustrative report is included at:

```text
examples/sample_AMZN_report.json
```

Live outputs are intentionally not committed by default.

## Portfolio talking points

This project demonstrates that I can:

- Build an applied NLP pipeline for financial text
- Retrieve and normalize live API data
- Design relevance filtering for noisy real-world inputs
- Diagnose and patch false positives without overfitting the full system
- Add a shadow-mode classifier to compare new AI logic safely against legacy rules
- Generate stable JSON outputs for frontend/backend integration
- Write regression tests for known AI data-quality failures
- Refactor a notebook prototype toward a production-style Python project

## Roadmap

- Convert the shadow relevance classifier into the primary decision layer after evaluation
- Add embedding-based semantic relevance classification
- Add RAG over prior news, prior Mood reports, and company context
- Add LLM-generated investor-style explanations with structured output validation
- Expose the pipeline through FastAPI
- Build a simple web dashboard
- Add logging, cost tracking, latency metrics, and model evaluation reports

## Limitations

- Live news depends on NewsAPI availability and query quality
- Sentiment models can misread sarcasm, weak product language, or complex financial context
- The current relevance classifier is still in shadow mode
- The system should be evaluated across more tickers before being treated as robust
- This project is for research and education, not investment advice
