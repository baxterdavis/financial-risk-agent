"""
main.py
Entry point — run from the CLI or call run_analysis() from your own code.

Usage:
    python main.py --ticker AAPL --company "Apple Inc" --rating AA+ --agency sp
    python main.py --ticker F    --company "Ford Motor Company" --rating BB+ --agency sp
"""
import argparse
from agent import run_agent
from report_generator import save_markdown_report, save_pdf_report


def run_analysis(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
    save_pdf:     bool = False,
) -> str:
    """
    Orchestrates the full pipeline and returns the report text.
    Call this function directly to integrate into a larger app or API.
    """
    # Run the AI agent
    report_text = run_agent(ticker, company_name, rating, agency)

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
    parser = argparse.ArgumentParser(description="Financial Risk Analysis Agent")

    parser.add_argument("--ticker",  required=True,  help="Stock ticker, e.g. AAPL")
    parser.add_argument("--company", required=True,  help="Company name, e.g. 'Apple Inc'")
    parser.add_argument("--rating",  required=True,  help="Credit rating, e.g. AA+ or Baa2")
    parser.add_argument("--agency",  default="sp",   choices=["sp", "moodys"],
                        help="Rating agency: sp or moodys (default: sp)")
    parser.add_argument("--pdf",     action="store_true", help="Also generate a PDF report")

    args = parser.parse_args()

    run_analysis(
        ticker=args.ticker,
        company_name=args.company,
        rating=args.rating,
        agency=args.agency,
        save_pdf=args.pdf,
    )