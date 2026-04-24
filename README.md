# Financial Risk Analysis Agent

An AI-powered financial risk analysis tool that combines live market data, credit rating models, and NLP-based news sentiment analysis to generate detailed company risk reports — automatically.

---

## What It Does

Given a company name, stock ticker, and credit rating, the agent:

1. **Pulls live financial metrics** from Yahoo Finance and SEC EDGAR filings
2. **Collects recent news** from RSS feeds, NewsAPI, and GDELT
3. **Scores news sentiment** using FinBERT — a BERT model trained specifically on financial language
4. **Calculates a composite risk score** (0–100) across three weighted dimensions:
   - Credit rating (40%)
   - Financial health — Debt/EBITDA, interest coverage, liquidity (40%)
   - News sentiment trend (20%)
5. **Generates a structured risk report** using a large language model (Groq / LLaMA 3.3 or Anthropic Claude)

---

## Architecture

```
User Input (ticker, company, credit rating)
        ↓
┌─────────────────────────────────────┐
│         DATA COLLECTION             │
│  ├── Financial metrics (yfinance)   │
│  ├── SEC filings (EDGAR)            │
│  └── News (RSS / NewsAPI / GDELT)   │
└─────────────────────────────────────┘
        ↓
┌─────────────────────────────────────┐
│       SENTIMENT & NLP LAYER         │
│  ├── FinBERT bulk sentiment         │
│  └── LLM deep article analysis      │
└─────────────────────────────────────┘
        ↓
┌─────────────────────────────────────┐
│        RISK SCORING ENGINE          │
│  ├── Credit rating → risk score     │
│  ├── Financial metrics → score      │
│  ├── Sentiment → risk signal        │
│  └── Composite weighted score       │
└─────────────────────────────────────┘
        ↓
┌─────────────────────────────────────┐
│         REPORT GENERATION           │
│  └── LLM-generated markdown/PDF     │
└─────────────────────────────────────┘
```

---

## Project Structure

```
financial-risk-agent/
│
├── main.py                 # CLI entry point
├── agent.py                # AI agent orchestrator (Groq + Anthropic)
├── config.py               # Settings, rating scales, API config
├── data_collector.py       # Financial metrics + news fetching
├── sentiment_analyzer.py   # FinBERT + LLM sentiment pipeline
├── risk_engine.py          # Composite risk scoring (0–100)
├── report_generator.py     # Markdown and PDF report output
├── company_db.py           # Excel company database reader
│
├── companies.xlsx          # Company database (ticker, rating, provider)
├── requirements.txt        # All dependencies
├── .env.example            # API key template
└── README.md
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/financial-risk-agent.git
cd financial-risk-agent
```

### 2. Create a virtual environment
```bash
# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Configure API keys
```bash
cp .env.example .env
```

Open `.env` and fill in your keys:

```
GROQ_API_KEY=your_groq_key        # Free at console.groq.com
NEWS_API_KEY=your_newsapi_key     # Free tier at newsapi.org (optional)
ANTHROPIC_API_KEY=your_key        # Optional — for Claude deep analysis
```

---

## Company Database (companies.xlsx)

The project uses an Excel spreadsheet as a local company database so you never have to type ratings or provider settings more than once.

### Excel Column Structure

| ticker | company\_name | rating | agency | provider |
|--------|--------------|--------|--------|----------|
| AAPL | Apple Inc | AA+ | sp | groq |
| BA | Boeing | BB+ | sp | groq |
| F | Ford Motor Company | BBB- | sp | groq |
| MSFT | Microsoft Corp | AAA | sp | anthropic |

### Adding a New Company

Either add a row directly in Excel, or let the CLI save it for you:

```bash
python main.py --ticker TSLA --company "Tesla Inc" --rating BB+ --agency sp --save
```

Next time you only need:
```bash
python main.py --ticker TSLA
```

---

## Usage

```bash
# Ticker only — pulls everything from companies.xlsx
python main.py --ticker AAPL

# Company name — partial match works
python main.py --company "Apple"

# Override the provider stored in Excel
python main.py --ticker BA --provider anthropic

# First time running a new company — save it for next time
python main.py --ticker TSLA --company "Tesla Inc" --rating BB+ --agency sp --save

# List all companies in your database
python main.py --list

# Generate a PDF report as well
python main.py --ticker F --pdf

# Use Claude instead of Groq
python main.py --ticker AAPL --provider anthropic
```

---

## AI Providers

The agent supports two AI providers for report generation:

| Provider | Model | Cost | Best For |
|----------|-------|------|---------|
| **Groq** (default) | LLaMA 3.3 70B | Free tier | Development and testing |
| **Anthropic** | Claude Sonnet | Pay per token (~$0.05/report) | Production quality reports |

Switch providers with the `--provider` flag or set a default per company in `companies.xlsx`.

---

## Sample Risk Score Output

| Company | Rating | Composite Score | Risk Tier |
|---------|--------|----------------|-----------|
| Apple Inc | AA+ | ~20 / 100 | Low Risk |
| Ford Motor | BBB- | ~58 / 100 | Moderate–High Risk |
| Boeing | BB+ | ~65 / 100 | High Risk |

---

## Key Technologies

| Technology | Role |
|-----------|------|
| `yfinance` | Live financial metrics from Yahoo Finance |
| `sec-edgar-downloader` | SEC 10-K and 10-Q filing retrieval |
| `feedparser` | RSS news feed parsing |
| `ProsusAI/finbert` | Financial-domain sentiment analysis |
| `Groq / LLaMA 3.3` | Report narrative generation (free tier) |
| `Anthropic Claude` | Agentic tool-use report generation (optional) |
| `openpyxl / pandas` | Excel company database reading and writing |
| `ReportLab` | PDF report rendering |

---

## Credit Rating Scale

| S&P | Moody's | Risk Score | Classification |
|-----|---------|-----------|----------------|
| AAA – AA | Aaa – Aa | 5 – 12 | Investment Grade — Very Low Risk |
| A – BBB | A – Baa | 15 – 42 | Investment Grade — Moderate Risk |
| BB – B | Ba – B | 52 – 80 | Speculative / High Yield |
| CCC – D | Caa – C | 85 – 100 | Near Default / Default |

---

##  Roadmap

- [ ] Streamlit web dashboard
- [ ] Private company support with manual metric entry
- [ ] Peer comparison across industry sectors
- [ ] Portfolio-level risk aggregation across all companies in Excel
- [ ] Email report delivery
- [ ] Historical score tracking over time
- [ ] Auto-update ratings from public sources

---

## Disclaimer

This tool is built for educational and research purposes. It is not financial advice. Credit ratings, financial metrics, and news sentiment are lagging or incomplete indicators and should not be used as the sole basis for investment decisions. Always consult a qualified financial professional.

---

## License

MIT License — free to use, modify, and distribute with attribution.