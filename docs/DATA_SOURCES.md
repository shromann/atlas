# Data Sources — Integration Assessment

## 1. lse-data (London Strategic Edge) — PRIMARY financial data provider

**Repository:** https://github.com/londonstrategicedge/lse-data
**Package:** `lse-data` (PyPI v3.0.3), MIT licensed, Python >=3.8.
**Role:** Python client for LSE Data 3.0; one key streams live prices and
downloads history.

### Capabilities
* Markets: US, UK, Canadian stocks; forex; crypto; futures; indices;
  commodities; US options (OPRA); CME Globex and Nasdaq TotalView (paid);
  macro series; bond yields; 18 reference collections.
* Historical OHLCV candles (timeframes 1s … 1mo), intraday prices, tick/trade
  slices, Level 2 book, Level 3 orders, bid/ask spreads, volume.
* Corporate actions: splits, dividends, insider trades.
* Macro: economic calendar, CPI, bond yields (US10Y etc.), economic releases.
* Reference: company profiles, financial reports, Commitments of Traders.
* Options: full chains with implied volatility and Greeks (computed twice daily),
  options flow (prints with premium and venue), option candles.
* Live streaming ticks (WebSocket) and async client.
* CSV and Parquet exports with SHA-256 verification.

### Limitations
* Requires an API key (`LSE_API_KEY` / `ATLAS_LSE_API_KEY`).
* Free plan: 50 GB/month, 12.5M rows/day, 60 calls/min, 50 Mbit/s, 10-year
  history. Paid tiers remove some limits.
* CME Globex and Nasdaq TotalView rows require paid subscriptions.
* One download at a time per key.
* London shares / European shares / crypto stream from a separate WebSocket.
* Replay of historical ticks via `stream(..., start=...)` was removed
  (2026-10-25); use `candles()`, `rows()` or `export()` for history.

### Adapter
`src/atlas/data/providers/lse.py` — `LSEProvider`. Raises a clear
`ProviderNotAvailableError` when no API key is configured; never fabricates
data.

## 2. NewsData.io — news / event intelligence

**URL:** https://newsdata.io/google-news-api
**Role:** REST source of global news and event intelligence (headlines,
timestamps, publishers, URLs, geographic references, entities, industries,
countries, economic/political developments).

### Notes
The public documentation page is JavaScript-rendered and could not be parsed
automatically; the adapter is built on the commonly documented request shape
(`GET /api/1/news?apikey=...&q=...`) and exposes a clear adapter boundary so
the integration can be corrected against the live spec.

### Adapter
`src/atlas/data/providers/newsdata.py` — `NewsDataProvider`. Requires an API
key (`NEWSDATA_API_KEY` / `ATLAS_NEWSDATA_API_KEY`). Raises a clear error when
no key is configured.

## 3. twscrape — social media / sentiment

**Repository:** https://github.com/vladkens/twscrape
**Package:** `twscrape` (PyPI v0.21.1), MIT licensed, Python >=3.10.
**Role:** Async library and CLI for X/Twitter Search and GraphQL endpoints;
multi-account rotation, built-in rate-limit handling, session persistence in
SQLite, proxies.

### Capabilities
Search, tweet details/replies/threads, users/timelines, lists, communities,
trends. Returns SNScrape-style models or raw responses; CLI emits JSON Lines.

### Limitations
* Requires authorised X/Twitter accounts (cookies `auth_token` + `ct0`).
* X/Twitter Terms of Service discourage multiple-account scraping; use
  responsibly and at your own discretion. Respect provider terms, access
  restrictions, privacy requirements and applicable law.
* Rate limits are tracked per account and per endpoint.

### Adapter
`src/atlas/data/providers/twscrape.py` — `TwscrapeProvider` (async-native;
`retrieve` runs on a fresh event loop for sync callers).

## 4. Synthetic — offline demonstration provider

**Role:** Generates synthetic financial and alternative data with a known,
planted predictive relationship (negative news sentiment → negative next-day
returns). **Intended solely for testing the pipeline without API credentials.**

### Limitation
Results derived from synthetic data must never be presented as validated
trading strategies.

## 5. Investigated but NOT integrated as libraries

| Source | Type | Reason |
|---|---|---|
| gods-eye-view | Browser application (Node.js), MIT | Not a Python library / not a programmatic data provider; geospatial visualisation tool |
| brue | Trade-entry language + broker connector, MIT | Not a data provider; execution-language reference for backtesting |
| lse-terminal | Desktop IDE (Windows/Mac), MIT | Separate application, not importable as a library |

## Data normalisation & timestamps

Every record preserves: source, original source ID, original (event)
timestamp, publication timestamp, observation timestamp, ingestion timestamp,
entities, instrument associations, data quality and the original payload. The
store enforces that experiments use only information publicly available at the
decision time (look-ahead bias control).

## Credentials

Keep provider credentials in environment variables or a secrets manager — never
in version control. See `.env.example`.
