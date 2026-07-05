# Mood Architecture Notes

Mood currently keeps the legacy relevance layer authoritative while running the v1 relevance classifier in shadow mode. This is intentional: it allows side-by-side evaluation before replacing production logic.

The next major engineering step is to extract `mood_engine.py` into smaller modules: ingestion, cleaning, relevance, sentiment, clustering, scoring, and reports.
