"""
company_db.py
Reads company data from companies.xlsx and provides lookup functions.
Acts as a local database so you don't have to type all arguments every time.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

EXCEL_PATH = Path("./companies.xlsx")


def _load_db() -> pd.DataFrame:
    """Load the Excel file into a DataFrame."""
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"Company database not found at {EXCEL_PATH}. "
            "Create companies.xlsx with columns: ticker, company_name, rating, agency, provider"
        )
    df = pd.read_excel(EXCEL_PATH, dtype=str)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.fillna("")
    return df


def lookup_by_ticker(ticker: str) -> dict | None:
    """Find a company record by ticker symbol. Case insensitive."""
    try:
        df = _load_db()
        match = df[df["ticker"].str.upper() == ticker.upper()]
        if match.empty:
            return None
        return match.iloc[0].to_dict()
    except FileNotFoundError as e:
        print(f"[CompanyDB] {e}")
        return None


def lookup_by_name(company_name: str) -> dict | None:
    """Find a company record by name. Partial match, case insensitive."""
    try:
        df = _load_db()
        match = df[df["company_name"].str.lower().str.contains(
            company_name.lower(), na=False
        )]
        if match.empty:
            return None
        return match.iloc[0].to_dict()
    except FileNotFoundError as e:
        print(f"[CompanyDB] {e}")
        return None


def list_all_companies() -> list[dict]:
    """Return all companies in the database."""
    try:
        df = _load_db()
        return df.to_dict(orient="records")
    except FileNotFoundError as e:
        print(f"[CompanyDB] {e}")
        return []


def add_company(
    ticker:       str,
    company_name: str,
    rating:       str,
    agency:       str = "sp",
    provider:     str = "groq",
) -> bool:
    """
    Add a new company to the Excel sheet.
    Creates the file if it doesn't exist.
    Returns True if successful.
    """
    new_row = {
        "ticker":       ticker.upper(),
        "company_name": company_name,
        "rating":       rating,
        "agency":       agency.lower(),
        "provider":     provider.lower(),
    }

    try:
        if EXCEL_PATH.exists():
            df = _load_db()
            # Update if ticker already exists
            exists = df["ticker"].str.upper() == ticker.upper()
            if exists.any():
                for key, val in new_row.items():
                    df.loc[exists, key] = val
                print(f"[CompanyDB] Updated existing entry for {ticker.upper()}")
            else:
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                print(f"[CompanyDB] Added {ticker.upper()} — {company_name}")
        else:
            df = pd.DataFrame([new_row])
            print(f"[CompanyDB] Created companies.xlsx and added {ticker.upper()}")

        df.to_excel(EXCEL_PATH, index=False)
        return True

    except Exception as e:
        print(f"[CompanyDB] Error saving: {e}")
        return False


def resolve_company(
    ticker:       str | None = None,
    company_name: str | None = None,
    rating:       str | None = None,
    agency:       str | None = None,
    provider:     str | None = None,
) -> dict | None:
    """
    Core lookup function — finds the company record and merges
    any CLI overrides on top of the stored defaults.

    Priority: CLI argument > Excel value > built-in default
    """
    record = {}

    # Try to find the company in the database
    if ticker:
        record = lookup_by_ticker(ticker) or {}
    if not record and company_name:
        record = lookup_by_name(company_name) or {}

    if not record:
        # Not in database — all required fields must be provided via CLI
        return None

    # Merge CLI overrides on top of stored values
    resolved = {
        "ticker":       (ticker       or record.get("ticker",       "")).upper(),
        "company_name": (company_name or record.get("company_name", "")),
        "rating":       (rating       or record.get("rating",       "")),
        "agency":       (agency       or record.get("agency",       "sp")).lower(),
        "provider":     (provider     or record.get("provider",     "groq")).lower(),
    }

    return resolved