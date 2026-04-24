"""
agent.py
Two agent implementations:
  - run_agent_groq      — free, single-prompt approach using Groq/LLaMA
  - run_agent_anthropic — agentic tool-use loop using Claude
  - run_agent           — router that picks the right one based on config
"""
import json

from groq.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from config import config
from data_collector import get_financial_metrics, collect_all_news
from sentiment_analyzer import analyze_articles, compute_aggregate_sentiment
from risk_engine import compute_composite_risk


# ── Shared System Prompt ──────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a senior financial risk analyst. When given company data, write a
comprehensive professional financial risk report covering:
  - Executive summary with risk score and tier
  - Credit rating analysis and what it means
  - Key financial health indicators (debt, liquidity, profitability)
  - News sentiment analysis and market trends
  - Specific risk flags and red flags
  - Forward-looking assessment
  - Analyst recommendation

Be specific, cite the numbers, and give actionable insights.
Format the report in clear sections using markdown.
"""


# ── Groq Agent ────────────────────────────────────────────────────────────────

def run_agent_groq(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
) -> str:
    """
    Collects all data in Python directly, then sends everything
    to Groq in one structured prompt. Free tier available.
    """
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)

    # Step 1: Collect all data
    print("[Agent] Fetching financial metrics...")
    metrics = get_financial_metrics(ticker)

    print("[Agent] Collecting news articles...")
    articles = collect_all_news(company_name, days_back=30, ticker=ticker)

    print("[Agent] Analyzing sentiment...")
    scored_articles   = analyze_articles(articles, deep_analysis_limit=0)
    sentiment_summary = compute_aggregate_sentiment(scored_articles)

    print("[Agent] Computing risk score...")
    risk = compute_composite_risk(
        rating=rating,
        metrics=metrics,
        sentiment_summary=sentiment_summary,
        agency=agency,
    )

    # Step 2: Build structured prompt
    prompt = f"""
Using the data below, write a detailed professional financial risk report.
Be specific, cite the numbers, and give actionable insights.
Format using markdown with clear sections.

═══════════════════════════════════════════
COMPANY: {metrics.get('company_name')} ({ticker})
SECTOR:  {metrics.get('sector')} / {metrics.get('industry')}
═══════════════════════════════════════════

CREDIT RATING
  Agency : {agency.upper()}
  Rating : {rating}
  Class  : {risk['rating_class']}

COMPOSITE RISK SCORE
  Score  : {risk['composite_score']} / 100
  Tier   : {risk['risk_tier']}
  Components:
    - Rating score    : {risk['rating_score']}
    - Financial score : {risk['financial_score']}
    - Sentiment risk  : {risk['sentiment_risk']}
    - Trend penalty   : {risk['trend_penalty']}

FINANCIAL METRICS
  Market Cap        : {metrics.get('market_cap')}
  Total Debt        : {metrics.get('total_debt')}
  Debt / EBITDA     : {metrics.get('debt_to_ebitda')}
  Debt / Equity     : {metrics.get('debt_to_equity')}
  Interest Coverage : {metrics.get('interest_coverage')}
  Current Ratio     : {metrics.get('current_ratio')}
  Profit Margins    : {metrics.get('profit_margins')}
  Free Cash Flow    : {metrics.get('free_cashflow')}
  Return on Equity  : {metrics.get('return_on_equity')}
  Return on Assets  : {metrics.get('return_on_assets')}

NEWS SENTIMENT ({sentiment_summary.get('article_count')} articles analyzed)
  Overall           : {sentiment_summary.get('label')}
  Sentiment Score   : {sentiment_summary.get('sentiment_score')} (0=bearish, 1=bullish)
  Trend             : {sentiment_summary.get('trend')}
  Positive Articles : {sentiment_summary.get('positive_pct')}%
  Negative Articles : {sentiment_summary.get('negative_pct')}%

RISK FLAGS
{chr(10).join(f'  ⚠️  {flag}' for flag in risk['risk_flags']) or '  None identified'}

═══════════════════════════════════════════

Write the report with these sections:
1. Executive Summary (include the risk score and tier prominently)
2. Credit Rating Analysis (what the rating means, historical context)
3. Financial Health Assessment (analyze each metric, flag concerns)
4. News Sentiment & Market Trends (what the news signals)
5. Key Risk Factors (specific, data-backed risks)
6. Forward-Looking Assessment (outlook and what to watch)
7. Analyst Recommendation (buy/hold/avoid from a credit perspective)
"""

    # Step 3: Send to Groq
    print("[Agent] Generating report with Groq...")
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=4096,
        temperature=0.3,
        messages=[
            ChatCompletionSystemMessageParam(role="system", content=SYSTEM_PROMPT),
            ChatCompletionUserMessageParam(role="user",   content=prompt),
        ],
    )

    result = response.choices[0].message.content
    print("[Agent] Report generation complete.")
    return result or "Error: no response from Groq"


# ── Anthropic Agent ───────────────────────────────────────────────────────────

def run_agent_anthropic(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
) -> str:
    """
    Agentic tool-use loop using Claude. Claude decides what data
    to fetch and calls each tool itself. Requires ANTHROPIC_API_KEY.
    """
    import anthropic
    from anthropic.types import (
        Message,
        MessageParam,
        ToolParam,
        ToolUseBlock,
        TextBlock,
    )

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # Tool definitions — Claude sees these and decides when to call them
    tools: list[ToolParam] = [
        ToolParam(
            name="get_financial_metrics",
            description="Fetch key financial ratios for a company using its stock ticker.",
            input_schema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker e.g. AAPL"}
                },
                "required": ["ticker"],
            },
        ),
        ToolParam(
            name="collect_news",
            description="Collect recent financial news articles about a company.",
            input_schema={
                "type": "object",
                "properties": {
                    "company_name": {"type": "string"},
                    "days_back":    {"type": "integer"},
                },
                "required": ["company_name"],
            },
        ),
        ToolParam(
            name="analyze_sentiment",
            description="Run sentiment analysis on a list of news articles.",
            input_schema={
                "type": "object",
                "properties": {
                    "articles": {
                        "type": "array",
                        "items": {"type": "object"},
                    }
                },
                "required": ["articles"],
            },
        ),
        ToolParam(
            name="compute_risk_score",
            description="Compute a composite financial risk score (0-100).",
            input_schema={
                "type": "object",
                "properties": {
                    "rating":            {"type": "string"},
                    "agency":            {"type": "string", "enum": ["sp", "moodys"]},
                    "metrics":           {"type": "object"},
                    "sentiment_summary": {"type": "object"},
                },
                "required": ["rating", "agency", "metrics", "sentiment_summary"],
            },
        ),
    ]

    def execute_tool(tool_name: str, tool_input: dict) -> str:
        """Route Claude's tool calls to actual Python functions."""
        if tool_name == "get_financial_metrics":
            result = get_financial_metrics(tool_input["ticker"])
            return json.dumps(result, default=str)

        elif tool_name == "collect_news":
            articles = collect_all_news(
                tool_input["company_name"],
                tool_input.get("days_back", 30),
                ticker=ticker,
            )
            preview = [
                {
                    "title":        a["title"],
                    "source":       a["source"],
                    "published_at": a["published_at"],
                    "description":  a["description"][:300],
                }
                for a in articles[:20]
            ]
            return json.dumps({"article_count": len(articles), "sample": preview})

        elif tool_name == "analyze_sentiment":
            scored    = analyze_articles(tool_input["articles"], deep_analysis_limit=5)
            aggregate = compute_aggregate_sentiment(scored)
            return json.dumps({"aggregate": aggregate, "scored_count": len(scored)}, default=str)

        elif tool_name == "compute_risk_score":
            result = compute_composite_risk(
                rating=tool_input["rating"],
                metrics=tool_input["metrics"],
                sentiment_summary=tool_input["sentiment_summary"],
                agency=tool_input.get("agency", "sp"),
            )
            return json.dumps(result, default=str)

        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    # Agentic loop
    messages: list[MessageParam] = [
        MessageParam(
            role="user",
            content=(
                f"Analyze the financial risk for {company_name} (ticker: {ticker}). "
                f"Their current {agency.upper()} credit rating is {rating}. "
                "Run a full analysis and produce a detailed risk report."
            ),
        )
    ]

    print(f"\n[Agent] Starting Claude analysis for {company_name} ({ticker})...")

    while True:
        response: Message = client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )

        tool_results: list[MessageParam] = []
        final_text = ""

        for block in response.content:
            if isinstance(block, ToolUseBlock):
                print(f"[Agent] → Calling tool: {block.name}")
                result_str = execute_tool(block.name, block.input)
                tool_results.append(
                    MessageParam(
                        role="user",
                        content=json.dumps({
                            "type":        "tool_result",
                            "tool_use_id": block.id,
                            "content":     result_str,
                        }),
                    )
                )
            elif isinstance(block, TextBlock):
                final_text = block.text

        if tool_results:
            first_block    = response.content[0]
            assistant_text = first_block.text if isinstance(first_block, TextBlock) else ""
            messages.append(MessageParam(role="assistant", content=assistant_text))
            messages.extend(tool_results)
        else:
            print("[Agent] Analysis complete.")
            return final_text

        if len(messages) > 30:
            print("[Agent] Max iterations reached.")
            return final_text or "Error: agent loop exceeded maximum iterations."


# ── Router ────────────────────────────────────────────────────────────────────

def run_agent(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
    provider:     str = "groq",
) -> str:
    """
    Routes to the correct agent based on the provider argument.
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