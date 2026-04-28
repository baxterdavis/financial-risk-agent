"""
sentiment_analyzer.py
Two-tier sentiment engine:
  1. FinBERT — fast bulk scoring of all articles
  2. Claude  — deep contextual analysis of top/flagged articles
"""
from __future__ import annotations
import json
from datetime import datetime, UTC
from transformers import pipeline
import anthropic
from anthropic.types import MessageParam, TextBlock

from config import config

# ── FinBERT (HuggingFace, runs locally, free) ─────────────────────────────────

_finbert = None  # lazy-loaded so import is fast


def _get_finbert():
    global _finbert
    if _finbert is None:
        print("[FinBERT] Loading model (first run downloads ~500MB)...")
        _finbert = pipeline(
            task="text-classification",       # ← use exact Literal type PyCharm expects
            model="ProsusAI/finbert",
        )
    return _finbert


def score_article_finbert(text: str) -> dict:
    """
    Returns: { label: 'positive'|'negative'|'neutral', score: float }
    """
    finbert = _get_finbert()
    text = text[:1000]  # FinBERT token limit
    result = finbert(text)[0]
    return {
        "label": result["label"].lower(),
        "score": round(result["score"], 4),
    }


def bulk_sentiment_finbert(articles: list[dict]) -> list[dict]:
    """
    Run FinBERT over all articles. Returns articles with sentiment fields added.
    """
    enriched = []
    for article in articles:
        text = f"{article.get('title', '')}. {article.get('description', '')}"
        sentiment = score_article_finbert(text)
        enriched.append({**article, **sentiment})
    return enriched


# ── Claude Deep Analysis ──────────────────────────────────────────────────────

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _client


DEEP_ANALYSIS_PROMPT = """
You are a senior credit analyst. Analyze the following financial news article and return ONLY a JSON object (no markdown, no explanation) with this exact structure:

{{
  "overall_sentiment": "bullish" | "bearish" | "neutral",
  "sentiment_score": <float 0.0 to 1.0, where 0=very bearish, 0.5=neutral, 1.0=very bullish>,
  "credit_impact": "positive" | "negative" | "neutral",
  "key_risks": [<string>, ...],
  "key_opportunities": [<string>, ...],
  "forward_looking_statements": [<string>, ...],
  "rating_change_signal": "upgrade_likely" | "downgrade_likely" | "stable" | "uncertain",
  "summary": "<2-sentence analyst summary>"
}}

Article:
{article_text}
"""


def deep_analyze_article(article: dict) -> dict:
    text = f"{article.get('title', '')}\n\n{article.get('content', article.get('description', ''))}"
    prompt = DEEP_ANALYSIS_PROMPT.format(article_text=text[:3000])

    try:
        client = _get_client()
        # With this
        response = client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=800,
            messages=[MessageParam(role="user", content=prompt)],
        )

        # Extract only TextBlocks — ignore ThinkingBlock and other types
        text_blocks = [b for b in response.content if isinstance(b, TextBlock)]
        if not text_blocks:
            return {}
        raw = text_blocks[0].text.strip()
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[Claude] Failed to parse response: {e}")
        return {}
    except (ConnectionError, TimeoutError) as e:
        print(f"[Claude] API call failed: {e}")
        return {}

def filter_relevant_articles(articles: list[dict], company_name: str, ticker: str = "") -> list[dict]:
    """
    Filter out articles where the company is only a passing mention.
    Keeps articles where the company appears in the title or
    appears multiple times in the description.
    """
    search_terms = [
        company_name.lower(),
        company_name.split()[0].lower(),
    ]
    if ticker:
        search_terms.append(ticker.lower())

    relevant = []
    for article in articles:
        title       = article.get("title", "").lower()
        description = article.get("description", "").lower()

        # Must appear in title OR appear 2+ times in description
        in_title       = any(term in title for term in search_terms)
        desc_mentions  = sum(description.count(term) for term in search_terms)

        if in_title or desc_mentions >= 2:
            relevant.append(article)

    print(f"[Sentiment] Relevance filter: {len(relevant)}/{len(articles)} articles kept")
    return relevant

def analyze_articles(
    articles:            list[dict],
    deep_analysis_limit: int = 10,
    company_name:        str = "",
    ticker:              str = "",
) -> list[dict]:
    """
    Full pipeline with relevance filtering before sentiment scoring.
    """
    # Step 0: Filter to relevant articles only
    if company_name:
        articles = filter_relevant_articles(articles, company_name, ticker)

    # Step 1: FinBERT bulk pass
    scored = bulk_sentiment_finbert(articles)

    # Step 2: Sort negative first
    scored.sort(key=lambda a: (
        0 if a.get("label") == "negative" else
        1 if a.get("label") == "neutral" else 2
    ))

    # Step 3: Claude deep pass on top articles
    if deep_analysis_limit > 0:
        print(f"[Sentiment] Running deep analysis on top {deep_analysis_limit} articles...")
        for i, article in enumerate(scored[:deep_analysis_limit]):
            deep = deep_analyze_article(article)
            scored[i]["deep_analysis"] = deep

    return scored


# ── Aggregate Sentiment Score ─────────────────────────────────────────────────

def compute_aggregate_sentiment(articles: list[dict]) -> dict:
    """
    Summarize sentiment across all analyzed articles.
    Returns a single sentiment snapshot for the company.
    """
    if not articles:
        return {"sentiment_score": 0.5, "label": "neutral", "article_count": 0}

    label_map = {"positive": 1.0, "neutral": 0.5, "negative": 0.0}
    scores = [label_map.get(a.get("label", "neutral"), 0.5) for a in articles]

    avg_score    = sum(scores) / len(scores)
    positive_pct = sum(1 for s in scores if s == 1.0) / len(scores)
    negative_pct = sum(1 for s in scores if s == 0.0) / len(scores)

    if avg_score >= 0.6:
        label = "bullish"
    elif avg_score <= 0.4:
        label = "bearish"
    else:
        label = "neutral"

    # Trend: compare first half vs second half of articles (sorted by date)
    mid = len(scores) // 2
    recent_avg = sum(scores[:mid]) / max(mid, 1)
    older_avg  = sum(scores[mid:]) / max(len(scores) - mid, 1)
    trend = "improving" if recent_avg > older_avg else "worsening" if recent_avg < older_avg else "stable"

    return {
        "sentiment_score":  round(avg_score, 3),
        "label":            label,
        "trend":            trend,
        "positive_pct":     round(positive_pct * 100, 1),
        "negative_pct":     round(negative_pct * 100, 1),
        "article_count":    len(articles),
        "analyzed_at":      datetime.now(UTC).isoformat(),
    }