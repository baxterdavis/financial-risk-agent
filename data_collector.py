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
    Two modes per feed:
      - Ticker-specific URLs: filter by company name (already targeted)
      - General feeds: return all entries (relevance filtered later by sentiment layer)
    """
    articles = []
    feed_stats = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
    }

    search_terms = [company_name.lower(), company_name.split()[0].lower()]
    if ticker:
        search_terms.append(ticker.lower())
    search_terms = list(dict.fromkeys(search_terms))

    # Feeds that return general market news — take everything, filter later
    general_feeds = {
        "yahoo_finance_news", "marketwatch_top", "marketwatch_markets",
        "cnbc_finance", "cnbc_business", "cnbc_earnings", "investing_com",
        "ft_markets", "nasdaq_news", "seekingalpha", "benzinga",
        "motley_fool", "investors_business",
    }

    for feed_name, feed_url in config.RSS_FEEDS.items():

        is_ticker_specific = "{ticker}" in feed_url

        if is_ticker_specific:
            if not ticker:
                continue
            feed_url = feed_url.replace("{ticker}", ticker)

        try:
            resp = requests.get(feed_url, timeout=10, headers=headers)
            resp.raise_for_status()
            feed          = feedparser.parse(resp.content)
            total_entries = len(feed.entries)

            if total_entries == 0:
                feed_stats.append(f"  [EMPTY]    {feed_name}")
                continue

            matched = 0
            for entry in feed.entries:
                title   = entry.get("title", "")
                summary = entry.get("summary", "")
                text    = f"{title} {summary}".lower()

                # Ticker-specific feeds — filter by company name
                # General feeds — take all entries, relevance filtered later
                if is_ticker_specific or feed_name not in general_feeds:
                    if not any(term in text for term in search_terms):
                        continue

                articles.append({
                    "source":       feed_name,
                    "title":        title,
                    "description":  summary[:500],
                    "content":      summary[:500],
                    "url":          entry.get("link", ""),
                    "published_at": entry.get("published", ""),
                })
                matched += 1

            feed_stats.append(
                f"  [{'OK' if matched > 0 else 'NO MATCH':8}] "
                f"{feed_name:<30} {matched}/{total_entries} pulled"
            )

        except requests.exceptions.RequestException as e:
            feed_stats.append(
                f"  [BLOCKED]  {feed_name:<30} {type(e).__name__}"
            )
        except ValueError as e:
            feed_stats.append(
                f"  [PARSE ERR] {feed_name:<30} {type(e).__name__}"
            )

    print(f"\n[RSS] Feed results for '{company_name}':")
    for stat in feed_stats:
        print(stat)
    print(f"[RSS] Total: {len(articles)} articles pulled\n")

    return articles

def fetch_news_yfinance(ticker: str) -> list[dict]:
    """
    Pull news directly from yfinance — most reliable ticker-specific source.
    Returns up to 20 articles. No API key required.
    """
    if not ticker:
        return []
    try:
        stock    = yf.Ticker(ticker)
        raw_news = stock.news or []
        articles = []
        for item in raw_news[:20]:
            content = item.get("content", {})
            articles.append({
                "source":       content.get("provider", {}).get("displayName", "Yahoo Finance"),
                "title":        content.get("title", ""),
                "description":  content.get("summary", content.get("title", ""))[:500],
                "content":      content.get("summary", content.get("title", ""))[:500],
                "url":          content.get("canonicalUrl", {}).get("url", ""),
                "published_at": content.get("pubDate", ""),
            })
        print(f"[yfinance News] {len(articles)} articles retrieved for {ticker}")
        return articles
    except (KeyError, AttributeError, Exception) as e:
        print(f"[yfinance News] Error: {type(e).__name__}")
        return []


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

def collect_all_news(
    company_name: str,
    days_back:    int = 30,
    ticker:       str = "",
) -> list[dict]:
    """
    Merge articles from all sources — yfinance first (most relevant),
    then NewsAPI, then RSS feeds. Deduplicate by URL.
    """
    # yfinance news is ticker-specific — best source
    yf_articles      = fetch_news_yfinance(ticker)

    # NewsAPI if key available
    newsapi_articles = fetch_news_newsapi(company_name, days_back)

    # RSS feeds — broad coverage, filtered by company name
    rss_articles     = fetch_news_rss(company_name, ticker)

    # GDELT as last resort
    gdelt_articles   = fetch_news_gdelt(company_name, min(days_back, 14))

    all_articles = yf_articles + newsapi_articles + rss_articles + gdelt_articles

    # Deduplicate by URL
    seen_urls: set[str] = set()
    unique:    list[dict] = []
    for article in all_articles:
        url = article.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique.append(article)
        elif not url:
            unique.append(article)

    print(f"[DataCollector] {len(unique)} unique articles for '{company_name}'")
    print(f"  yfinance: {len(yf_articles)} | NewsAPI: {len(newsapi_articles)} | RSS: {len(rss_articles)} | GDELT: {len(gdelt_articles)}")
    return unique