"""
agent.py
Three-stage pipeline:
  Stage 1 — data_collector:   gathers raw financial data and news with sources
  Stage 2 — data_evaluator:   checks completeness and flags missing data
  Stage 3 — report_writer:    generates fact-dense report with cited numbers

Two implementations:
  run_agent_groq      — free, Groq/LLaMA
  run_agent_anthropic — Claude with tool-use
  run_agent           — router
"""
from datetime import datetime

from groq.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from config import config
from data_collector import get_financial_metrics, collect_all_news
from sentiment_analyzer import analyze_articles, compute_aggregate_sentiment
from risk_engine import compute_composite_risk


# ── Stage Prompts ─────────────────────────────────────────────────────────────

def _build_collector_prompt(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str,
    metrics:      dict,
    articles:     list[dict],
    sentiment:    dict,
    risk:         dict,
) -> str:
    """
    Stage 1 prompt — instructs the LLM to organize all raw data
    into verified, sourced sections before any analysis happens.
    """
    # Format articles for the prompt
    article_block = ""
    for i, a in enumerate(articles[:15], 1):
        article_block += (
            f"  {i}. [{a.get('published_at', 'No date')[:10]}] "
            f"{a.get('source', 'Unknown')} — {a.get('title', 'No title')}\n"
            f"     {a.get('description', '')[:200]}\n"
            f"     URL: {a.get('url', 'No URL')}\n\n"
        )
    if not article_block:
        article_block = "  No articles retrieved.\n"

    return f"""
You are a financial data collector. Your ONLY job in this stage is to organize
the raw data below into clearly sourced, fact-verified sections.
Do NOT analyze or editorialize — only report exact numbers with their sources.
If a number is missing, explicitly write: [DATA UNAVAILABLE]

════════════════════════════════════════════════════
RAW FINANCIAL DATA FOR: {company_name} ({ticker})
Data retrieved: {datetime.now().strftime("%B %d, %Y at %H:%M UTC")}
════════════════════════════════════════════════════

CREDIT RATING
  Agency  : {agency.upper()}
  Rating  : {rating}
  Class   : {risk.get('rating_class', '[DATA UNAVAILABLE]')}

BALANCE SHEET
  Market Cap          : {metrics.get('market_cap', '[DATA UNAVAILABLE]')}
  Enterprise Value    : {metrics.get('enterprise_value', '[DATA UNAVAILABLE]')}
  Total Debt          : {metrics.get('total_debt', '[DATA UNAVAILABLE]')}
  Total Cash          : {metrics.get('total_cash', '[DATA UNAVAILABLE]')}
  Free Cash Flow      : {metrics.get('free_cashflow', '[DATA UNAVAILABLE]')}
  Operating Cash Flow : {metrics.get('operating_cashflow', '[DATA UNAVAILABLE]')}

LEVERAGE & COVERAGE
  Debt / EBITDA       : {metrics.get('debt_to_ebitda', '[DATA UNAVAILABLE]')}
  Debt / Equity       : {metrics.get('debt_to_equity', '[DATA UNAVAILABLE]')}
  Interest Coverage   : {metrics.get('interest_coverage', '[DATA UNAVAILABLE]')}
  Current Ratio       : {metrics.get('current_ratio', '[DATA UNAVAILABLE]')}
  Quick Ratio         : {metrics.get('quick_ratio', '[DATA UNAVAILABLE]')}

PROFITABILITY
  EBITDA              : {metrics.get('ebitda', '[DATA UNAVAILABLE]')}
  Operating Margins   : {metrics.get('operating_margins', '[DATA UNAVAILABLE]')}
  Profit Margins      : {metrics.get('profit_margins', '[DATA UNAVAILABLE]')}
  Return on Equity    : {metrics.get('return_on_equity', '[DATA UNAVAILABLE]')}
  Return on Assets    : {metrics.get('return_on_assets', '[DATA UNAVAILABLE]')}

VALUATION
  P/E Ratio           : {metrics.get('pe_ratio', '[DATA UNAVAILABLE]')}
  EV / EBITDA         : {metrics.get('ev_to_ebitda', '[DATA UNAVAILABLE]')}

SECTOR & INDUSTRY
  Sector              : {metrics.get('sector', '[DATA UNAVAILABLE]')}
  Industry            : {metrics.get('industry', '[DATA UNAVAILABLE]')}

COMPOSITE RISK SCORE
  Overall Score       : {risk.get('composite_score', '[DATA UNAVAILABLE]')} / 100
  Risk Tier           : {risk.get('risk_tier', '[DATA UNAVAILABLE]')}
  Rating Component    : {risk.get('rating_score', '[DATA UNAVAILABLE]')} / 100 (weight: 40%)
  Financial Component : {risk.get('financial_score', '[DATA UNAVAILABLE]')} / 100 (weight: 40%)
  Sentiment Component : {risk.get('sentiment_risk', '[DATA UNAVAILABLE]')} / 100 (weight: 20%)
  Trend Penalty       : {risk.get('trend_penalty', 0)} points

FINANCIAL RISK FLAGS
{chr(10).join(f"  ⚠️  {flag}" for flag in risk.get('risk_flags', [])) or "  None identified"}

NEWS SENTIMENT ANALYSIS
  Articles Analyzed   : {sentiment.get('article_count', 0)}
  Overall Sentiment   : {sentiment.get('label', '[DATA UNAVAILABLE]')}
  Sentiment Score     : {sentiment.get('sentiment_score', '[DATA UNAVAILABLE]')} (0.0=bearish → 1.0=bullish)
  Trend Direction     : {sentiment.get('trend', '[DATA UNAVAILABLE]')}
  Positive Articles   : {sentiment.get('positive_pct', '[DATA UNAVAILABLE]')}%
  Negative Articles   : {sentiment.get('negative_pct', '[DATA UNAVAILABLE]')}%

RAW NEWS ARTICLES ({len(articles)} total retrieved)
{article_block}
════════════════════════════════════════════════════

OUTPUT INSTRUCTIONS:
Organize the above into these exact sections.
Use the exact numbers provided. Do not round or summarize figures.
Flag every [DATA UNAVAILABLE] field explicitly.

## VERIFIED MARKET DATA
[List every metric with exact value and note source as "Yahoo Finance via yfinance"]

## CREDIT RISK PROFILE
[List rating, class, composite score breakdown with exact component scores]

## FINANCIAL HEALTH METRICS
[List every ratio with exact value — flag any that are concerning vs healthy]

## RISK FLAGS IDENTIFIED
[List every flag from the data, or state "No flags identified"]

## NEWS ARTICLES RETRIEVED
[List every article with date, source, headline, and URL]

## SENTIMENT SUMMARY
[List exact sentiment figures with article counts]

## DATA GAPS
[List every field that returned [DATA UNAVAILABLE] — be specific]
"""


def _build_evaluator_prompt(collected_data: str, company_name: str) -> str:
    """
    Stage 2 prompt — quality control check before the report is written.
    Returns a structured evaluation with pass/fail on each data category.
    """
    return f"""
You are a strict financial data quality evaluator for {company_name}.

Review the collected data below and evaluate each category.
Be specific — cite exact numbers that are present or missing.

COLLECTED DATA:
{collected_data}

════════════════════════════════════════════════════
EVALUATE EACH CATEGORY:

COMPLETENESS CHECK
  Credit Rating Data     : [PRESENT/MISSING] — [exact value if present]
  Composite Risk Score   : [PRESENT/MISSING] — [exact score if present]
  Debt Metrics           : [PRESENT/MISSING] — [list which ratios present]
  Profitability Metrics  : [PRESENT/MISSING] — [list which margins present]
  Liquidity Metrics      : [PRESENT/MISSING] — [list which ratios present]
  News Articles          : [PRESENT/MISSING] — [exact count if present]
  Sentiment Score        : [PRESENT/MISSING] — [exact score if present]
  Risk Flags             : [PRESENT/MISSING] — [count if present]

DATA QUALITY
  Numbers are exact      : [YES/NO] — [notes]
  Sources cited          : [YES/NO] — [notes]
  Data gaps identified   : [YES/NO] — [list gaps]

OVERALL RATING: [EXCELLENT/GOOD/FAIR/POOR]
  EXCELLENT = all categories present, exact numbers, sources cited
  GOOD      = most categories present, minor gaps
  FAIR      = key metrics missing but enough for partial analysis
  POOR      = critical data missing, cannot produce reliable report

GAPS TO FLAG IN REPORT:
[List every missing data point the report writer must explicitly acknowledge]

PROCEED TO REPORT: [YES/NO]
[YES if rating is GOOD or above, NO if POOR]
"""


def _build_report_prompt(
    company_name:   str,
    ticker:         str,
    rating:         str,
    agency:         str,
    collected_data: str,
    evaluation:     str,
    risk:           dict,
    sentiment:      dict,
    articles:       list[dict],
) -> str:
    """
    Stage 3 prompt — writes the final report using only verified data.
    Every claim must be backed by a number or source from Stage 1.
    """
    article_citations = ""
    for i, a in enumerate(articles[:10], 1):
        article_citations += (
            f"[{i}] {a.get('source', 'Unknown')} — "
            f"\"{a.get('title', 'No title')}\" — "
            f"{a.get('published_at', '')[:10]} — "
            f"{a.get('url', 'No URL')}\n"
        )

    return f"""
You are writing an institutional-quality financial risk report for {company_name} ({ticker}).

STRICT RULES:
- Every claim MUST cite a specific number from the verified data
- Every number MUST include its unit (x, %, $, points)
- Every news reference MUST include source name and date
- If data is unavailable for a section, say so explicitly — do not estimate
- Do not use vague language like "strong" or "weak" without a number to back it up

VERIFIED DATA:
{collected_data}

DATA QUALITY EVALUATION:
{evaluation}

ARTICLE CITATIONS AVAILABLE:
{article_citations}

════════════════════════════════════════════════════
Write the report using EXACTLY this structure:

# {company_name} ({ticker}) — Financial Risk Report
**Report Date:** {datetime.now().strftime("%B %d, %Y at %H:%M UTC")}
**Rating:** {rating.upper()} ({agency.upper()}) | **Risk Class:** {risk.get('rating_class', 'Unknown')}
**Data Sources:** Yahoo Finance (yfinance), SEC EDGAR, RSS News Feeds

---

## Executive Summary

**Composite Risk Score: {risk.get('composite_score', 'N/A')} / 100 — {risk.get('risk_tier', 'N/A')}**

| Component | Score | Weight | Contribution |
|-----------|-------|--------|-------------|
| Credit Rating ({rating}) | {risk.get('rating_score', 'N/A')} / 100 | 40% | [calculate: score × 0.40] |
| Financial Health | {risk.get('financial_score', 'N/A')} / 100 | 40% | [calculate: score × 0.40] |
| News Sentiment | {risk.get('sentiment_risk', 'N/A')} / 100 | 20% | [calculate: score × 0.20] |
| Trend Penalty | {risk.get('trend_penalty', 0)} pts | — | Added directly |

[2-3 sentence summary citing the top 2 risk drivers by their actual scores]

---

## Credit Rating Analysis

- **Agency:** {agency.upper()}
- **Rating:** {rating}
- **Classification:** {risk.get('rating_class', 'N/A')}
- **Rating Risk Score:** {risk.get('rating_score', 'N/A')} / 100

[Explain what this rating means in practical terms — payment priority, default probability context,
investment grade vs speculative boundary. Cite the exact score.]

---

## Financial Health Assessment

### Leverage & Debt
[For each metric below, state the value, what it means, and whether it is a risk signal]
- Debt / EBITDA: [value from data] — [interpretation with industry context]
- Debt / Equity: [value from data] — [interpretation]
- Interest Coverage: [value from data] — [interpretation: >3x considered adequate]
- Total Debt: [value from data]
- Total Cash: [value from data]
- Net Debt Position: [calculate if both available, otherwise state unavailable]

### Liquidity
- Current Ratio: [value] — [interpretation: <1.0 signals risk]
- Quick Ratio: [value] — [interpretation]
- Free Cash Flow: [value] — [positive/negative signal]

### Profitability
- EBITDA: [value]
- Operating Margins: [value] — [industry context if possible]
- Profit Margins: [value]
- Return on Equity: [value]
- Return on Assets: [value]

### Risk Flags From Scoring Model
[List every flag identified with the exact metric value that triggered it]
[If none: state "No financial risk flags identified by scoring model"]

---

## News Sentiment Analysis

**Sentiment Score: {sentiment.get('sentiment_score', 'N/A')} / 1.0
({sentiment.get('label', 'N/A').upper()} — {sentiment.get('trend', 'N/A')} trend)**

| Metric | Value |
|--------|-------|
| Articles Analyzed | {sentiment.get('article_count', 0)} |
| Positive Articles | {sentiment.get('positive_pct', 'N/A')}% |
| Negative Articles | {sentiment.get('negative_pct', 'N/A')}% |
| Trend Direction | {sentiment.get('trend', 'N/A')} |

### Recent News Coverage
[List every article from the citations above in this format:]
- **[Date]** — [Source]: "[Headline]" — Sentiment: [positive/negative/neutral]
  [One sentence on why this is relevant to credit risk]
  Source: [URL]

[If fewer than 3 articles: explicitly state the article count and note limited coverage]

---

## Composite Risk Score Breakdown

**Final Score: {risk.get('composite_score', 'N/A')} / 100**

[Walk through the math explicitly:]
- Rating component: {risk.get('rating_score', 'N/A')} × 0.40 = [result]
- Financial component: {risk.get('financial_score', 'N/A')} × 0.40 = [result]
- Sentiment component: {risk.get('sentiment_risk', 'N/A')} × 0.20 = [result]
- Trend penalty: {risk.get('trend_penalty', 0)} points
- **Total: [sum of above] = {risk.get('composite_score', 'N/A')}**

Risk tier thresholds: 0–25 Low | 26–50 Moderate | 51–75 High | 76–100 Critical

---

## Data Quality & Limitations

[List every [DATA UNAVAILABLE] field from the evaluation]
[State which sections of this report are affected by missing data]
[Note the data retrieval timestamp]

---

## Analyst Recommendation

[Based ONLY on the numbers in this report — no speculation]
[State: hold/monitor/avoid with the specific metrics driving that view]
[Cite the composite score, the single biggest risk flag, and the sentiment trend]

---

*This report is generated for informational and research purposes only.
It is not financial advice. All figures sourced from Yahoo Finance (yfinance),
SEC EDGAR, and public RSS news feeds as of {datetime.now().strftime("%B %d, %Y")}.
Consult a qualified financial professional before making investment decisions.*
"""


# ── Data Collection Helper ────────────────────────────────────────────────────

def _collect_pipeline_data(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str,
) -> tuple[dict, list[dict], dict, dict]:
    """
    Runs the data collection pipeline and returns all raw data.
    Returns: (metrics, articles, sentiment_summary, risk)
    """
    print("[Agent] Fetching financial metrics...")
    metrics = get_financial_metrics(ticker)

    print("[Agent] Collecting news articles...")
    articles = collect_all_news(company_name, days_back=30, ticker=ticker)

    print("[Agent] Analyzing sentiment...")
    scored_articles = analyze_articles(
        articles,
        deep_analysis_limit=0,
        company_name=company_name,
        ticker=ticker,
    )
    sentiment_summary = compute_aggregate_sentiment(scored_articles)

    print("[Agent] Computing risk score...")
    risk = compute_composite_risk(
        rating=rating,
        metrics=metrics,
        sentiment_summary=sentiment_summary,
        agency=agency,
    )

    return metrics, articles, sentiment_summary, risk


# ── Groq Agent ────────────────────────────────────────────────────────────────

def run_agent_groq(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
) -> str:
    """
    Three-stage pipeline using Groq:
      Stage 1: Data collector organizes raw data into sourced sections
      Stage 2: Evaluator checks completeness and flags gaps
      Stage 3: Report writer produces fact-dense cited report
    """
    from groq import Groq
    client = Groq(api_key=config.GROQ_API_KEY)

    # ── Collect all raw data ──────────────────────────────────────────────────
    metrics, articles, sentiment_summary, risk = _collect_pipeline_data(
        ticker, company_name, rating, agency
    )

    def call_groq(system: str, user: str, max_tokens: int = 2048) -> str:
        """Helper to call Groq with consistent settings."""
        response = client.chat.completions.create(
            model=config.GROQ_MODEL,
            max_tokens=max_tokens,
            temperature=0.1,        # very low — we want facts not creativity
            messages=[
                ChatCompletionSystemMessageParam(role="system", content=system),
                ChatCompletionUserMessageParam(role="user",     content=user),
            ],
        )
        return response.choices[0].message.content or ""

    # ── Stage 1: Data Collection ──────────────────────────────────────────────
    print("[Agent] Stage 1: Organizing and verifying raw data...")
    collector_prompt = _build_collector_prompt(
        ticker, company_name, rating, agency,
        metrics, articles, sentiment_summary, risk
    )
    collected_data = call_groq(
        system="You are a financial data organizer. Report exact figures only. Never estimate or round.",
        user=collector_prompt,
        max_tokens=2048,
    )
    print("[Agent] Stage 1 complete.")

    # ── Stage 2: Quality Evaluation ───────────────────────────────────────────
    print("[Agent] Stage 2: Evaluating data completeness...")
    evaluator_prompt = _build_evaluator_prompt(collected_data, company_name)
    evaluation = call_groq(
        system="You are a strict data quality evaluator. Be specific about what is present and missing.",
        user=evaluator_prompt,
        max_tokens=1024,
    )
    print("[Agent] Stage 2 complete.")

    # ── Stage 3: Report Generation ────────────────────────────────────────────
    print("[Agent] Stage 3: Generating fact-dense report...")
    report_prompt = _build_report_prompt(
        company_name, ticker, rating, agency,
        collected_data, evaluation, risk, sentiment_summary, articles
    )
    report = call_groq(
        system=(
            "You are an institutional financial analyst. "
            "Every claim requires a number. Every number requires a source. "
            "Never use vague language without data to back it up."
        ),
        user=report_prompt,
        max_tokens=4096,
    )
    print("[Agent] Report generation complete.")

    return report


# ── Anthropic Agent ───────────────────────────────────────────────────────────

def run_agent_anthropic(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
) -> str:
    """
    Three-stage pipeline using Claude.
    Same structure as Groq version but uses Anthropic SDK.
    """
    import anthropic
    from anthropic.types import TextBlock

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # ── Collect all raw data ──────────────────────────────────────────────────
    metrics, articles, sentiment_summary, risk = _collect_pipeline_data(
        ticker, company_name, rating, agency
    )

    def call_claude(system: str, user: str, max_tokens: int = 2048) -> str:
        """Helper to call Claude with consistent settings."""
        from anthropic.types import MessageParam, Message

        response: Message = client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[MessageParam(role="user", content=user)],
        )
        text_blocks = [b for b in response.content if isinstance(b, TextBlock)]
        return text_blocks[0].text.strip() if text_blocks else ""

    # ── Stage 1: Data Collection ──────────────────────────────────────────────
    print("[Agent] Stage 1: Organizing and verifying raw data...")
    collector_prompt = _build_collector_prompt(
        ticker, company_name, rating, agency,
        metrics, articles, sentiment_summary, risk
    )
    collected_data = call_claude(
        system="You are a financial data organizer. Report exact figures only. Never estimate or round.",
        user=collector_prompt,
        max_tokens=2048,
    )
    print("[Agent] Stage 1 complete.")

    # ── Stage 2: Quality Evaluation ───────────────────────────────────────────
    print("[Agent] Stage 2: Evaluating data completeness...")
    evaluator_prompt = _build_evaluator_prompt(collected_data, company_name)
    evaluation = call_claude(
        system="You are a strict data quality evaluator. Be specific about what is present and missing.",
        user=evaluator_prompt,
        max_tokens=1024,
    )
    print("[Agent] Stage 2 complete.")

    # ── Stage 3: Report Generation ────────────────────────────────────────────
    print("[Agent] Stage 3: Generating fact-dense report...")
    report_prompt = _build_report_prompt(
        company_name, ticker, rating, agency,
        collected_data, evaluation, risk, sentiment_summary, articles
    )
    report = call_claude(
        system=(
            "You are an institutional financial analyst. "
            "Every claim requires a number. Every number requires a source. "
            "Never use vague language without data to back it up."
        ),
        user=report_prompt,
        max_tokens=4096,
    )
    print("[Agent] Report generation complete.")

    return report


# ── Router ────────────────────────────────────────────────────────────────────

def run_agent(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
    provider:     str = "groq",
) -> str:
    """
    Routes to the correct agent based on provider.
    provider: 'groq' (default, free) or 'anthropic' (requires API key)
    """
    if provider == "anthropic":
        if not config.ANTHROPIC_API_KEY:
            print("[Agent] No Anthropic key found — falling back to Groq.")
            return run_agent_groq(ticker, company_name, rating, agency)
        return run_agent_anthropic(ticker, company_name, rating, agency)

    if provider == "groq":
        if not config.GROQ_API_KEY:
            print("[Agent] No Groq key found — check your .env file.")
            return "Error: No Groq API key configured."
        return run_agent_groq(ticker, company_name, rating, agency)

    return f"Error: Unknown provider '{provider}'. Use 'groq' or 'anthropic'."