"""
config.py
Central configuration — loads from .env and exposes typed settings.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # AI
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    CLAUDE_MODEL: str = "claude-sonnet-4-20250514"

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = "llama-3.3-70b-versatile"  # best free model on Groq

    # News
    NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "")
    FMP_API_KEY: str = os.getenv("FMP_API_KEY", "")

    # Premium (optional)
    REFINITIV_APP_KEY: str = os.getenv("REFINITIV_APP_KEY", "")
    BLOOMBERG_API_KEY: str = os.getenv("BLOOMBERG_API_KEY", "")

    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./financial_agent.db")

    # Cache
    CACHE_TTL: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

    # Rating scale mappings ────────────────────────────────────────────────────
    SP_RATING_RISK: dict = {
        "AAA": 5,  "AA+": 8,  "AA": 10,  "AA-": 12,
        "A+":  15, "A":   18, "A-":  22,
        "BBB+": 28, "BBB": 35, "BBB-": 42,          # ← investment grade floor
        "BB+": 52, "BB":  58, "BB-":  64,
        "B+":  70, "B":   75, "B-":   80,
        "CCC+": 85, "CCC": 90, "CCC-": 94,
        "CC":  97, "C":   99, "D":   100,
    }

    MOODYS_RATING_RISK: dict = {
        "Aaa": 5,  "Aa1": 8,  "Aa2": 10, "Aa3": 12,
        "A1":  15, "A2":  18, "A3":  22,
        "Baa1": 28, "Baa2": 35, "Baa3": 42,
        "Ba1": 52, "Ba2": 58, "Ba3": 64,
        "B1":  70, "B2":  75, "B3":  80,
        "Caa1": 85, "Caa2": 90, "Caa3": 94,
        "Ca":  97, "C":  100,
    }

    # GDELT free news API
    GDELT_URL: str = "https://api.gdeltproject.org/api/v2/doc/doc"

    # RSS feeds (free, no key required)
    RSS_FEEDS: dict = {
        "yahoo_finance_news": "https://finance.yahoo.com/rss/topstories",
        "yahoo_finance_market": "https://finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
        "marketwatch": "https://feeds.marketwatch.com/marketwatch/topstories",
        "investing_com": "https://www.investing.com/rss/news.rss",
        "seekingalpha_market": "https://seekingalpha.com/market_currents.xml",
        "cnbc_finance": "https://www.cnbc.com/id/10000664/device/rss/rss.html",
        "cnbc_earnings": "https://www.cnbc.com/id/15839069/device/rss/rss.html",
    }


config = Config()