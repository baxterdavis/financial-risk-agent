"""
main.py
Entry point — run from the CLI or call run_analysis() from your own code.

Usage:
    # Free — uses Groq (default)
    python main.py --ticker AAPL --company "Apple Inc" --rating AA+ --agency sp

    # Uses Claude (requires Anthropic API key)
    python main.py --ticker BA --company "Boeing" --rating BB+ --agency sp --provider anthropic

    # Generate a PDF as well
    python main.py --ticker F --company "Ford Motor Company" --rating BBB- --pdf
"""
import argparse
from agent import run_agent
from report_generator import save_markdown_report, save_pdf_report


def run_analysis(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str  = "sp",
    provider:     str  = "groq",
    save_pdf:     bool = False,
) -> str:
    """
    Runs the full pipeline and returns the report text.
    Call this directly to integrate into a larger app or API.
    """
    print(f"\n{'='*60}")
    print(f"  Financial Risk Analysis")
    print(f"  Company  : {company_name} ({ticker})")
    print(f"  Rating   : {rating.upper()} ({agency.upper()})")
    print(f"  Provider : {provider.capitalize()}")
    print(f"{'='*60}\n")

    # Run the agent
    report_text = run_agent(
        ticker=ticker,
        company_name=company_name,
        rating=rating,
        agency=agency,
        provider=provider,
    )

    # Save outputs
    md_path = save_markdown_report(report_text, company_name)

    if save_pdf:
        save_pdf_report(report_text, company_name)

    print(f"\n{'='*60}")
    print("REPORT PREVIEW (first 500 chars):")
    print('='*60)
    print(report_text[:500])
    print("...\n")
    print(f"Full report saved to: {md_path}")

    return report_text


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Financial Risk Analysis Agent",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--ticker",
        required=True,
        help="Stock ticker symbol, e.g. AAPL"
    )
    parser.add_argument(
        "--company",
        required=True,
        help="Full company name, e.g. 'Apple Inc'"
    )
    parser.add_argument(
        "--rating",
        required=True,
        help="Credit rating, e.g. AA+ or Baa2"
    )
    parser.add_argument(
        "--agency",
        default="sp",
        choices=["sp", "moodys"],
        help="Rating agency: sp or moodys (default: sp)"
    )
    parser.add_argument(
        "--provider",
        default="groq",
        choices=["groq", "anthropic"],
        help=(
            "AI provider for report generation:\n"
            "  groq      — free, uses LLaMA 3.3 via Groq (default)\n"
            "  anthropic — uses Claude, requires ANTHROPIC_API_KEY"
        )
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also generate a PDF version of the report"
    )

    args = parser.parse_args()

    run_analysis(
        ticker=args.ticker,
        company_name=args.company,
        rating=args.rating,
        agency=args.agency,
        provider=args.provider,
        save_pdf=args.pdf,
    )