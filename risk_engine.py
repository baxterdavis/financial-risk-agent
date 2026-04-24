"""
risk_engine.py
Combines credit ratings, financial metrics, and news sentiment
into a single composite risk score (0–100).
"""
from __future__ import annotations
from config import config

def _to_float(value) -> float | None:
    """Safely cast any value to float, returning None if not possible."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _to_int(value) -> int | None:
    """Safely cast any value to int, returning None if not possible."""
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


# ── Rating Lookup ─────────────────────────────────────────────────────────────

def get_rating_risk_score(rating: str, agency: str = "sp") -> int:
    """
    Convert a letter rating to a 0–100 risk score.
    agency: 'sp' or 'moodys'
    """
    if agency == "moodys":
        return config.MOODYS_RATING_RISK.get(rating, 50)
    return config.SP_RATING_RISK.get(rating, 50)


def classify_rating(rating: str, agency: str = "sp") -> str:
    score = get_rating_risk_score(rating, agency)
    if score <= 42:
        return "Investment Grade"
    elif score <= 64:
        return "Speculative / High Yield"
    elif score <= 90:
        return "Highly Speculative"
    else:
        return "Near Default / Default"


# ── Financial Health Score (0–100, higher = riskier) ─────────────────────────

def score_financial_metrics(metrics: dict) -> dict:
    scores = {}
    flags  = []

    # Cast all values upfront — eliminates all type warnings
    debt_ebitda = _to_float(metrics.get("debt_to_ebitda"))
    coverage    = _to_float(metrics.get("interest_coverage"))
    current     = _to_float(metrics.get("current_ratio"))
    margins     = _to_float(metrics.get("profit_margins"))
    fcf         = _to_float(metrics.get("free_cashflow"))

    # Debt/EBITDA
    if debt_ebitda is not None:
        if debt_ebitda < 2:
            scores["debt_ebitda"] = 10
        elif debt_ebitda < 3:
            scores["debt_ebitda"] = 25
        elif debt_ebitda < 4:
            scores["debt_ebitda"] = 45
        elif debt_ebitda < 6:
            scores["debt_ebitda"] = 65
        else:
            scores["debt_ebitda"] = 85
            flags.append(f"High Debt/EBITDA ratio of {debt_ebitda:.1f}x")

    # Interest Coverage
    if coverage is not None:
        if coverage > 10:
            scores["interest_coverage"] = 5
        elif coverage > 5:
            scores["interest_coverage"] = 20
        elif coverage > 3:
            scores["interest_coverage"] = 45
        elif coverage > 1.5:
            scores["interest_coverage"] = 70
        else:
            scores["interest_coverage"] = 90
            flags.append(f"Dangerously low interest coverage: {coverage:.1f}x")

    # Current Ratio
    if current is not None:
        if current > 2:
            scores["current_ratio"] = 10
        elif current > 1.5:
            scores["current_ratio"] = 25
        elif current > 1:
            scores["current_ratio"] = 50
        else:
            scores["current_ratio"] = 80
            flags.append(f"Current ratio below 1.0: {current:.2f}")

    # Profit Margins
    if margins is not None:
        if margins > 0.15:
            scores["margins"] = 10
        elif margins > 0.05:
            scores["margins"] = 30
        elif margins > 0:
            scores["margins"] = 55
        else:
            scores["margins"] = 85
            flags.append("Negative profit margins")

    # Free Cash Flow
    if fcf is not None:
        scores["fcf"] = 15 if fcf > 0 else 70
        if fcf < 0:
            flags.append("Negative free cash flow")

    financial_score = sum(scores.values()) / len(scores) if scores else 50.0

    return {
        "financial_score":      round(financial_score, 1),
        "sub_scores":           scores,
        "financial_risk_flags": flags,
    }


# ── Composite Risk Score ───────────────────────────────────────────────────────

def compute_composite_risk(
    rating:            str,
    metrics:           dict,
    sentiment_summary: dict,
    agency:            str = "sp",
) -> dict:

    rating_score    = get_rating_risk_score(rating, agency)
    fin_result      = score_financial_metrics(metrics)
    financial_score = _to_float(fin_result["financial_score"]) or 50.0

    raw_sent     = _to_float(sentiment_summary.get("sentiment_score")) or 0.5
    sentiment_risk = round((1 - raw_sent) * 100, 1)

    trend         = sentiment_summary.get("trend", "stable")
    trend_penalty = 8 if trend == "worsening" else -5 if trend == "improving" else 0

    composite = (
        0.40 * rating_score +
        0.40 * financial_score +
        0.20 * sentiment_risk +
        trend_penalty
    )
    composite = max(0.0, min(100.0, round(composite, 1)))

    if composite <= 25:
        tier, tier_color = "Low Risk", "green"
    elif composite <= 50:
        tier, tier_color = "Moderate Risk", "yellow"
    elif composite <= 75:
        tier, tier_color = "High Risk", "orange"
    else:
        tier, tier_color = "Critical Risk", "red"

    return {
        "composite_score":  composite,
        "risk_tier":        tier,
        "tier_color":       tier_color,
        "rating_score":     rating_score,
        "financial_score":  financial_score,
        "sentiment_risk":   sentiment_risk,
        "trend_penalty":    trend_penalty,
        "rating_class":     classify_rating(rating, agency),
        "sub_scores":       fin_result["sub_scores"],
        "risk_flags":       fin_result["financial_risk_flags"],
    }