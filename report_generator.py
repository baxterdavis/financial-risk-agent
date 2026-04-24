"""
report_generator.py
Saves the agent's markdown report to disk and optionally renders a PDF.
"""
from __future__ import annotations
from datetime import datetime, UTC
from pathlib import Path

# Optional PDF rendering — pip install reportlab
REPORTLAB_AVAILABLE = False
try:
    import reportlab
    REPORTLAB_AVAILABLE = True
except ImportError:
    pass


OUTPUT_DIR = Path("./reports")
OUTPUT_DIR.mkdir(exist_ok=True)


def save_markdown_report(report_text: str, company_name: str) -> str:
    """Save report as a .md file. Returns the file path."""
    safe_name = company_name.replace(" ", "_").replace("/", "-")
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    filepath = OUTPUT_DIR / f"{safe_name}_risk_report_{timestamp}.md"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"# Financial Risk Report: {company_name}\n")
        f.write(f"*Generated: {datetime.now(UTC).strftime('%B %d, %Y %H:%M UTC')}*\n\n")
        f.write("---\n\n")
        f.write(report_text)

    print(f"[Report] Markdown saved: {filepath}")
    return str(filepath)


def save_pdf_report(report_text: str, company_name: str) -> str | None:
    if not REPORTLAB_AVAILABLE:
        print("[Report] ReportLab not installed — skipping PDF. Run: pip install reportlab")
        return None

    # Import inside the function — avoids all Final/reassignment warnings
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet

    safe_name = company_name.replace(" ", "_").replace("/", "-")
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    filepath  = OUTPUT_DIR / f"{safe_name}_risk_report_{timestamp}.pdf"

    doc    = SimpleDocTemplate(str(filepath), pagesize=letter)
    styles = getSampleStyleSheet()

    story = [
        Paragraph(f"Financial Risk Report: {company_name}", styles["Title"]),
        Paragraph(
            f"Generated: {datetime.now(UTC).strftime('%B %d, %Y %H:%M UTC')}",
            styles["Normal"]
        ),
        Spacer(1, 12),
    ]

    for line in report_text.split("\n"):
        line = line.strip()
        if not line:
            story.append(Spacer(1, 6))
        elif line.startswith("## "):
            story.append(Paragraph(line[3:], styles["Heading2"]))
        elif line.startswith("### "):
            story.append(Paragraph(line[4:], styles["Heading3"]))
        elif line.startswith("# "):
            story.append(Paragraph(line[2:], styles["Heading1"]))
        else:
            story.append(Paragraph(line.replace("**", ""), styles["Normal"]))

    doc.build(story)
    print(f"[Report] PDF saved: {filepath}")
    return str(filepath)