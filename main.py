"""
main.py
Entry point with Excel company database support.

Usage examples:

  # Ticker only — everything else loaded from companies.xlsx
  python main.py --ticker AAPL

  # Company name only — partial match works
  python main.py --company "Apple"

  # Override just the provider stored in Excel
  python main.py --ticker BA --provider anthropic

  # First time running a new company — save it for next time
  python main.py --ticker TSLA --company "Tesla Inc" --rating BB+ --agency sp --save

  # List all companies in your database
  python main.py --list

  # Generate PDF as well
  python main.py --ticker F --pdf
"""
import argparse
import sys

from agent import run_agent
from report_generator import save_markdown_report, save_pdf_report
from company_db import resolve_company, add_company, list_all_companies


# ── Core Analysis Function ────────────────────────────────────────────────────

def run_analysis(
    analysis_ticker:       str,
    analysis_company_name: str,
    analysis_rating:       str,
    analysis_agency:       str  = "sp",
    analysis_provider:     str  = "groq",
    analysis_save_pdf:     bool = False,
) -> str:
    """
    Runs the full pipeline and returns the report text.
    Call this directly to integrate into a larger app or API.
    """
    print(f"\n{'='*60}")
    print(f"  Financial Risk Analysis")
    print(f"  Company  : {analysis_company_name} ({analysis_ticker})")
    print(f"  Rating   : {analysis_rating.upper()} ({analysis_agency.upper()})")
    print(f"  Provider : {analysis_provider.capitalize()}")
    print(f"{'='*60}\n")

    report_text = run_agent(
        ticker=analysis_ticker,
        company_name=analysis_company_name,
        rating=analysis_rating,
        agency=analysis_agency,
        provider=analysis_provider,
    )

    md_path = save_markdown_report(report_text, analysis_company_name)

    if analysis_save_pdf:
        save_pdf_report(report_text, analysis_company_name)

    print(f"\n{'='*60}")
    print("REPORT PREVIEW (first 500 chars):")
    print(f"{'='*60}")
    print(report_text[:500])
    print("...\n")
    print(f"Full report saved to: {md_path}")

    return report_text


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Financial Risk Analysis Agent",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Lookup arguments — only one needed if company is in Excel
    parser.add_argument("--ticker",  help="Stock ticker, e.g. AAPL")
    parser.add_argument("--company", help="Company name, e.g. 'Apple Inc'")

    # Optional overrides — pulled from Excel if not provided
    parser.add_argument("--rating",   help="Credit rating, e.g. AA+ or Baa2")
    parser.add_argument("--agency",   choices=["sp", "moodys"], help="Rating agency")
    parser.add_argument("--provider", choices=["groq", "anthropic"], help="AI provider")

    # Actions
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save this company to companies.xlsx for future use"
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also generate a PDF report"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all companies in the database"
    )

    args = parser.parse_args()

    # ── List companies and exit ───────────────────────────────────────────────
    if args.list:
        all_companies = list_all_companies()
        if not all_companies:
            print("No companies in database yet. Add one with --save.")
        else:
            print(f"\n{'─'*65}")
            print(f"  {'TICKER':<8} {'COMPANY':<30} {'RATING':<8} {'AGENCY':<8} PROVIDER")
            print(f"{'─'*65}")
            for entry in all_companies:
                print(
                    f"  {entry.get('ticker', ''):<8} "
                    f"{entry.get('company_name', ''):<30} "
                    f"{entry.get('rating', ''):<8} "
                    f"{entry.get('agency', ''):<8} "
                    f"{entry.get('provider', '')}"
                )
            print(f"{'─'*65}\n")
        sys.exit(0)

    # ── Resolve company from database or CLI args ─────────────────────────────
    resolved = resolve_company(
        ticker=args.ticker,
        company_name=args.company,
        rating=args.rating,
        agency=args.agency,
        provider=args.provider,
    )

    if resolved:
        # Found in database — apply any CLI overrides on top
        final_ticker       = resolved["ticker"]
        final_company_name = resolved["company_name"]
        final_rating       = resolved["rating"]
        final_agency       = resolved["agency"]
        final_provider     = resolved["provider"]

        # CLI arguments always override stored values
        if args.rating:   final_rating    = args.rating
        if args.agency:   final_agency    = args.agency
        if args.provider: final_provider  = args.provider

        print(f"[DB] Loaded from companies.xlsx: {final_company_name} ({final_ticker})")

    else:
        # Not in database — validate all required fields are present
        missing_args = []
        if not args.ticker:  missing_args.append("--ticker")
        if not args.company: missing_args.append("--company")
        if not args.rating:  missing_args.append("--rating")

        if missing_args:
            print(
                f"\n[Error] '{args.ticker or args.company}' not found in companies.xlsx.\n"
                f"Missing required arguments: {', '.join(missing_args)}\n\n"
                f"Either:\n"
                f"  1. Add it to companies.xlsx manually\n"
                f"  2. Provide all arguments and use --save to store for next time:\n"
                f"     python main.py "
                f"--ticker {args.ticker or 'TICK'} "
                f"--company 'Company Name' "
                f"--rating AA+ "
                f"--agency sp "
                f"--save\n"
            )
            sys.exit(1)

        final_ticker       = args.ticker.upper()
        final_company_name = args.company
        final_rating       = args.rating
        final_agency       = args.agency   or "sp"
        final_provider     = args.provider or "groq"

    # ── Save to database if requested ─────────────────────────────────────────
    if args.save:
        add_company(
            ticker=final_ticker,
            company_name=final_company_name,
            rating=final_rating,
            agency=final_agency,
            provider=final_provider,
        )

    # ── Final validation ──────────────────────────────────────────────────────
    if not final_rating:
        print(
            f"[Error] No rating found for {final_ticker}. "
            f"Provide --rating or update companies.xlsx."
        )
        sys.exit(1)

    # ── Run the analysis ──────────────────────────────────────────────────────
    run_analysis(
        analysis_ticker=final_ticker,
        analysis_company_name=final_company_name,
        analysis_rating=final_rating,
        analysis_agency=final_agency,
        analysis_provider=final_provider,
        analysis_save_pdf=args.pdf,
    )