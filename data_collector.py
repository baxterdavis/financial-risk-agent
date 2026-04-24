"""
data_collector.py
Fetches financial metrics, SEC filings, and news articles.
All external I/O lives here — keeps other modules clean.
"""
import feedparser
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta, UTC
from sec_edgar_downloader import Downloader

from config import config


# ── Financial Metrics (yfinance) ──────────────────────────────────────────────

def get_financial_metrics(ticker: str) -> dict:
    """
    Pull key financial health indicators from Yahoo Finance.
    Returns a flat dict of ratios used in risk scoring.
    """
    stock = yf.Ticker(ticker)
    info = stock.info

    metrics = {
        "ticker": ticker,
        "company_name":        info.get("longName", ticker),
        "sector":              info.get("sector", "Unknown"),
        "industry":            info.get("industry", "Unknown"),
        "market_cap":          info.get("marketCap"),
        "enterprise_value":    info.get("enterpriseValue"),

        # Debt & leverage
        "total_debt":          info.get("totalDebt"),
        "total_cash":          info.get("totalCash"),
        "debt_to_equity":      info.get("debtToEquity"),
        "current_ratio":       info.get("currentRatio"),
        "quick_ratio":         info.get("quickRatio"),

        # Profitability
        "ebitda":              info.get("ebitda"),
        "operating_margins":   info.get("operatingMargins"),
        "profit_margins":      info.get("profitMargins"),
        "return_on_equity":    info.get("returnOnEquity"),
        "return_on_assets":    info.get("returnOnAssets"),

        # Cash flow
        "free_cashflow":       info.get("freeCashflow"),
        "operating_cashflow":  info.get("operatingCashflow"),

        # Coverage
        "interest_coverage":   _compute_interest_coverage(stock),

        # Valuation
        "pe_ratio":            info.get("trailingPE"),
        "ev_to_ebitda":        info.get("enterpriseToEbitda"),

        "retrieved_at": datetime.now(UTC).isoformat(),
    }

    # Debt/EBITDA — critical for credit analysis
    # With this
    try:
        raw_debt = metrics["total_debt"]
        raw_ebitda = metrics["ebitda"]
        if raw_debt is not None and raw_ebitda is not None:
            total_debt = float(raw_debt)
            ebitda = float(raw_ebitda)
            metrics["debt_to_ebitda"] = total_debt / ebitda if ebitda != 0 else None
        else:
            metrics["debt_to_ebitda"] = None
    except (TypeError, ValueError):
        metrics["debt_to_ebitda"] = None

    return metrics


def _compute_interest_coverage(stock: yf.Ticker) -> float | None:
    """EBIT / Interest Expense from income statement."""
    try:
        income = stock.financials
        ebit = income.loc["EBIT"].iloc[0]
        interest = income.loc["Interest Expense"].iloc[0]
        if interest and interest != 0:
            return abs(ebit / interest)
    except (KeyError, ZeroDivisionError, TypeError):
        pass
    return None


def get_price_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Historical OHLCV for volatility & trend analysis."""
    stock = yf.Ticker(ticker)
    return stock.history(period=period)


# ── SEC EDGAR Filings ─────────────────────────────────────────────────────────

def download_sec_filings(ticker: str, filing_type: str = "10-K", limit: int = 1) -> str:
    """
    Download SEC filings to ./sec_filings/<ticker>/
    Returns the local directory path.
    """
    dl = Downloader("FinancialRiskAgent", "agent@example.com", "./sec_filings")
    filing_type = filing_type or "10-K"
    dl.get(filing_type, ticker, limit=limit)
    return f"./sec_filings/{ticker}/{filing_type}/"


# ── News: NewsAPI ─────────────────────────────────────────────────────────────

def fetch_news_newsapi(company_name: str, days_back: int = 30) -> list[dict]:
    if not config.NEWS_API_KEY:
        print("[NewsAPI] No API key — skipping.")
        return []
    try:
        from newsapi.newsapi_client import NewsApiClient
        client = NewsApiClient(api_key=config.NEWS_API_KEY)
        from_date = (datetime.now(UTC) - timedelta(days=days_back)).strftime("%Y-%m-%d")
        response = client.get_everything(
            q=f'"{company_name}" AND (financial OR earnings OR debt OR credit OR rating)',
            from_param=from_date,
            language="en",
            sort_by="relevancy",
            page_size=50,
        )
        articles = []
        for a in response.get("articles", []):
            articles.append({
                "source":       a["source"]["name"],
                "title":        a["title"] or "",
                "description":  a["description"] or "",
                "content":      a["content"] or "",
                "url":          a["url"] or "",
                "published_at": a["publishedAt"] or "",
            })
        return articles
    except Exception as e:
        print(f"[NewsAPI] Error: {type(e).__name__}")
        return []


# ── News: RSS Feeds (free, no key) ────────────────────────────────────────────

def fetch_news_rss(company_name: str, ticker: str = "") -> list[dict]:
    """
    Pull articles mentioning the company from free RSS feeds.
    Good zero-cost fallback.
    """
    articles = []

    # Build search terms — checks company name, first word, and ticker
    search_terms = [
        company_name.lower(),
        company_name.split()[0].lower(),   # e.g. "boeing" from "Boeing Co"
    ]
    if ticker:
        search_terms.append(ticker.lower())

    for feed_name, feed_url in config.RSS_FEEDS.items():
        # Handle ticker-specific feed URLs
        if "{ticker}" in feed_url:
            if not ticker:
                continue                              # skip if no ticker provided
            feed_url = feed_url.replace("{ticker}", ticker)

        try:
            feed = feedparser.parse(feed_url)

            if not feed.entries:
                print(f"[RSS] No entries from {feed_name}")
                continue

            matched = 0
            for entry in feed.entries:
                text = (
                    f"{entry.get('title', '')} "
                    f"{entry.get('summary', '')}"
                ).lower()

                if any(term in text for term in search_terms):
                    articles.append({
                        "source":       feed_name,
                        "title":        entry.get("title", ""),
                        "description":  entry.get("summary", ""),
                        "content":      entry.get("summary", ""),
                        "url":          entry.get("link", ""),
                        "published_at": entry.get("published", ""),
                    })
                    matched += 1

            print(f"[RSS] {feed_name}: {matched} matches from {len(feed.entries)} entries")

        except (requests.exceptions.RequestException, ValueError) as e:
            print(f"[RSS] Unavailable, skipping {feed_name}: {type(e).__name__}")

    return articles


# ── News: GDELT (free, massive archive) ───────────────────────────────────────

def fetch_news_gdelt(company_name: str, days_back: int = 14) -> list[dict]:
    params = {
        "query":      f'"{company_name}" sourcelang:english',
        "mode":       "artlist",
        "maxrecords": 50,
        "format":     "json",
        "timespan":   f"{days_back}d",
        "sort":       "datedesc",
    }
    try:
        resp = requests.get(config.GDELT_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        articles = []
        for a in data.get("articles", []):
            articles.append({
                "source":       a.get("domain", "GDELT"),
                "title":        a.get("title", ""),
                "description":  a.get("title", ""),
                "content":      a.get("title", ""),
                "url":          a.get("url", ""),
                "published_at": a.get("seendate", ""),
            })
        return articles
    except requests.exceptions.RequestException as e:
        print(f"[GDELT] Unavailable, skipping: {type(e).__name__}")
        return []
    except ValueError as e:
        print(f"[GDELT] Failed to parse response: {e}")
        return []


# ── Aggregator ────────────────────────────────────────────────────────────────

def collect_all_news(company_name: str, days_back: int = 30, ticker: str = "") -> list[dict]:
    """
    Merge articles from all available sources, deduplicate by URL.
    """
    newsapi_articles = fetch_news_newsapi(company_name, days_back)
    rss_articles     = fetch_news_rss(company_name, ticker)
    gdelt_articles   = fetch_news_gdelt(company_name, min(days_back, 14))

    all_articles = newsapi_articles + rss_articles + gdelt_articles

    # Deduplicate by URL
    seen_urls: set[str] = set()
    unique: list[dict] = []
    for article in all_articles:
        url = article.get("url", "")
        if url not in seen_urls:
            seen_urls.add(url)
            unique.append(article)

    print(f"[DataCollector] {len(unique)} unique articles found for '{company_name}'")
    return unique
