# TCS Financial Forecasting Agent

A production-ready **FastAPI** and **LangChain** AI agent application that generates structured, evidence-grounded **qualitative business outlook forecasts** for **Tata Consultancy Services (TCS)**. Moving beyond single-turn Q&A, the agent dynamically discovers and downloads TCS quarterly filings and earnings call transcripts from Screener.in / BSE exchange links, extracts multi-quarter quantitative financial trends, runs semantic Retrieval-Augmented Generation (RAG) across historical earnings call transcripts using **FAISS** and **HuggingFace** embeddings, synthesizes a qualitative outlook via **Google Gemini** (`gemini-3.5-flash-lite`) multi-turn tool calling, validates the output with **Pydantic v2**, and persists every `POST /forecast` request and response to **MySQL 8.0**.

---

## Table of Contents

1. [Project Title and Introduction](#tcs-financial-forecasting-agent)
2. [Table of Contents](#table-of-contents)
3. [Project Overview and Objectives](#project-overview-and-objectives)
4. [Main Features](#main-features)
5. [System Architecture](#system-architecture)
6. [Project Directory Structure](#project-directory-structure)
7. [Technology Stack and Design Rationale](#technology-stack-and-design-rationale)
8. [Core Tools](#core-tools)
9. [Agent Orchestration and Master Prompts](#agent-orchestration-and-master-prompts)
10. [RAG Architecture and Workflow](#rag-architecture-and-workflow)
11. [Financial Data Extraction Workflow](#financial-data-extraction-workflow)
12. [Guardrails, Validation and Error Handling](#guardrails-validation-and-error-handling)
13. [TCS Financial Data Sources and Provenance](#tcs-financial-data-sources-and-provenance)
14. [Installation and Configuration](#installation-and-configuration)
15. [How to Run the Application](#how-to-run-the-application)
16. [API Reference and Examples](#api-reference-and-examples)
17. [MySQL Database Design and Persistence](#mysql-database-design-and-persistence)
18. [Verified Testing and End-to-End Results](#verified-testing-and-end-to-end-results)
19. [Sample Live Forecast Outcome](#sample-live-forecast-outcome)
20. [Limitations, Trade-offs and Future Improvements](#limitations-trade-offs-and-future-improvements)
21. [Disclaimer](#disclaimer)

---

## Project Overview and Objectives

Equity research for IT services companies requires synthesizing **hard quantitative trajectories** (revenue momentum, operating margin compression/expansion in basis points, net profit, and cash flow) alongside **qualitative management commentary** (deal pipeline/TCV, AI adoption, client discretionary spending, seasonal furloughs, and M&A integration headwinds).

This project automates that synthesis end-to-end with the following objectives:

- **Automated Multi-Quarter Document Discovery:** Dynamically scrape Screener.in (`https://www.screener.in/company/TCS/consolidated/`) to discover and download the latest earnings call transcript PDFs and consolidated quarterly results tables without hardcoded document URLs.
- **Deterministic Quantitative Extraction:** Compute QoQ and YoY revenue/profit growth and operating margin pressure directly from Screener quarterly tables, Screener Excel workbooks (`TCS.xlsx`), and annual report PDFs—eliminating LLM arithmetic errors or numeric hallucinations.
- **Semantic Transcript Analysis (RAG):** Index earnings call transcripts into a persisted FAISS vector store and retrieve quarter-attributed evidence across 10 analytical dimensions.
- **Agentic Synthesis & Strict JSON Control:** Orchestrate specialized LangChain tools via Google Gemini (`gemini-3.5-flash-lite`) with `thought_signature` preservation and validate every forecast against a strict Pydantic v2 `ForecastResponse` schema.
- **Full Auditability:** Persist every incoming forecast request, generated JSON payload, status, and timestamp into MySQL 8.0 (`forecast_logs`).

---

## Main Features

- **LangChain Multi-Turn Tool-Calling Agent (`app/agent.py`):** Uses `ChatGoogleGenerativeAI.bind_tools()` with explicit `ToolMessage(name=...)` responses and automatic retry + evidence-only fallback handling.
- **Dynamic Document Collector (`app/documents/collector.py`):** Discovers BSE/exchange transcript PDFs and Screener quarterly results, validates PDF magic bytes and extractable text, detects fiscal quarters (`app/fiscal.py`), and deduplicates by SHA-256 hash and fiscal quarter.
- **Multi-Source Financial Extractor (`FinancialDataExtractorTool`):** Combines `screener_quarterly_results.json`, `TCS.xlsx` (`Data Sheet` + generic sheets), and annual report PDFs (`PyMuPDF` / `pdfplumber` + regex).
- **10-Dimension Qualitative RAG (`QualitativeAnalysisTool`):** Queries a disk-persisted FAISS index with SHA-256 + embedding-model change detection (`vectorstore/source_manifest.json`).
- **Optional Live Market Context (`MarketDataTool`):** Fetches live `TCS.NS` price and 52-week range from Yahoo Finance alongside cached Screener valuation ratios (Market Cap, P/E, ROE, ROCE).
- **FastAPI REST API & Swagger UI (`app/main.py`):** Exposes `/`, `/health`, `/documents/collect`, `/forecast`, `/forecasts`, and interactive OpenAPI docs at `/docs`.
- **MySQL 8.0 Forecast Audit Persistence (`app/database.py`, `app/models.py`):** Auto-creates the `tcs_forecast` database and `forecast_logs` table on startup to store `POST /forecast` requests/responses (separate from standard Uvicorn HTTP access logs) and fails soft if the database is temporarily unreachable.

---

## System Architecture

```mermaid
flowchart TD
    Client["Client / Swagger UI"] -->|"POST /forecast"| API["FastAPI (app/main.py)"]
    API -->|"ensure documents"| Collector["DocumentCollector (app/documents/collector.py)"]
    Collector -->|"Scrape & download"| Screener["Screener.in + BSE Filings"]
    Collector -->|"Save & deduplicate"| DataDir["data/ (PDFs, Excel, JSON, Manifest)"]

    API -->|"generate_forecast()"| Agent["ForecastAgent (app/agent.py)<br/>LangChain bind_tools + Gemini 3.5 Flash Lite"]

    Agent -->|"Tool Call 1"| FinTool["FinancialDataExtractorTool"]
    Agent -->|"Tool Call 2"| QualTool["QualitativeAnalysisTool"]
    Agent -.->|"Optional Tool Call"| MktTool["MarketDataTool"]
    Agent -.->|"Optional Tool Call"| DocTool["DocumentCollectorTool"]

    FinTool -->|"Read JSON / Excel / PDFs"| DataDir
    QualTool -->|"Similarity Search (top_k=6)"| FAISS["FAISS Vector Store<br/>(all-MiniLM-L6-v2)"]
    DataDir -->|"Chunk & Embed on change"| FAISS
    MktTool -.->|"HTTP Quote + Cached Ratios"| Yahoo["Yahoo Finance API"]

    Agent -->|"Structured JSON"| Schema["Pydantic v2 Validation<br/>(ForecastResponse)"]
    Schema -->|"Persist forecast log"| MySQL[("MySQL 8.0<br/>tcs_forecast.forecast_logs")]
    Schema -->|"HTTP 200 JSON"| Client
```

### Request-to-Forecast Workflow

1. **Request Ingestion (`POST /forecast`):** FastAPI validates the incoming `ForecastRequest` (`company`, `query`, `quarters`, `refresh_documents`).
2. **On-Demand Document Readiness (`_ensure_documents`):** If `refresh_documents=True` or fewer than `quarters` transcripts exist locally, `collect_documents()` fetches the latest transcripts and quarterly table from Screener.in.
3. **Multi-Turn Agent Execution (`_run_tool_calling_loop`):**
   - `ForecastAgent` sends the system prompt (`app/prompts/forecast_prompt.txt`) and task prompt to `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`) with bound tools.
   - Gemini invokes `FinancialDataExtractorTool` and `QualitativeAnalysisTool` (and optionally `MarketDataTool` / `DocumentCollectorTool`).
   - Each tool output is returned as a `ToolMessage(content=..., tool_call_id=..., name=...)` while `langchain-google-genai` preserves Gemini 3 `thought_signature` metadata across turns.
4. **JSON Extraction & Validation:** The final model output is stripped of any accidental code fences, parsed as JSON, and validated against `ForecastResponse`.
5. **Audit Persistence & Response:** The request and validated response are serialized to JSON and stored in MySQL (`forecast_logs`), and the `ForecastResponse` is returned to the client.

---

## Project Directory Structure

```text
tcs-financial-forecast-agent/
├── app/
│   ├── __init__.py                  # Package version (__version__ = "1.0.0")
│   ├── main.py                      # FastAPI app, lifespan startup, endpoints, exception handlers
│   ├── config.py                    # Pydantic BaseSettings (.env loading & derived paths)
│   ├── fiscal.py                    # TCS Apr-Mar FiscalQuarter parser & period detection
│   ├── database.py                  # SQLAlchemy MySQL 8.0 engine, auto-DB & table init
│   ├── models.py                    # SQLAlchemy ORM model: ForecastLog (forecast_logs)
│   ├── schemas.py                   # Pydantic v2 request/response/health/log schemas
│   ├── agent.py                     # LangChain bind_tools ForecastAgent, retries & fallback
│   ├── documents/
│   │   ├── __init__.py
│   │   └── collector.py             # Screener.in scraper, PDF validator, SHA-256 manifest
│   ├── prompts/
│   │   └── forecast_prompt.txt      # Master system prompt with grounding & JSON schema rules
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── loader.py                # File discovery & PyMuPDF/pdfplumber PDF text extraction
│   │   ├── chunker.py               # RecursiveCharacterTextSplitter (1000 chars / 200 overlap)
│   │   ├── embeddings.py            # Cached HuggingFace / Gemini embedding factory
│   │   └── vector_store.py          # FAISS index builder, loader & SHA-256 change detection
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── financial_extractor.py   # FinancialDataExtractorTool
│   │   ├── qualitative_analysis.py  # QualitativeAnalysisTool (FAISS RAG)
│   │   ├── document_collector.py    # DocumentCollectorTool
│   │   └── market_data.py           # Optional MarketDataTool (Yahoo Finance + top ratios)
│   └── utils/
│       ├── __init__.py
│       └── logger.py                # Console (stdout) + logs/app.log file logger
├── data/
│   ├── documents_manifest.json      # Provenance manifest (SHA-256, quarter, source URL)
│   ├── excel/
│   │   ├── TCS.xlsx                 # Screener exported workbook (Data Sheet)
│   │   └── screener_quarterly_results.json # Scraped consolidated quarterly results + top ratios
│   ├── reports/                     # Annual report PDFs (FY2024, FY2025, FY2026)
│   └── transcripts/                 # Earnings call transcript PDFs (Q2 FY26 - Q2 FY27)
├── vectorstore/
│   ├── source_manifest.json         # Transcript hash + embedding signature for cache invalidation
│   └── transcripts_faiss/           # Persisted FAISS index (index.faiss, index.pkl)
├── logs/
│   └── app.log                      # Application log file
├── tests/                           # Pytest unit & integration tests (29 tests)
│   ├── conftest.py                  # Isolated SQLite & temp-directory fixtures
│   ├── test_collector.py            # Fiscal parser, Screener HTML parser & MarketDataTool tests
│   ├── test_database.py             # ForecastLog persistence tests
│   ├── test_financial_extractor.py  # Regex, PDF, Excel & trend extraction tests
│   ├── test_forecast_endpoint.py    # FastAPI endpoint & schema validation tests
│   └── test_rag.py                  # Discovery, PDF loading, chunking & FAISS manifest tests
├── .env.example                     # Sample environment configuration template
├── .gitignore
├── pytest.ini                       # Pytest configuration (pythonpath = ., asyncio_mode = auto)
├── requirements.txt                 # Exact pinned Python dependencies
└── README.md
```

---

## Technology Stack and Design Rationale

| Component | Package / Technology | Version | Design Rationale |
|---|---|---|---|
| **Language** | Python | 3.12 (3.10+) | Modern typing, async support, rich AI/data ecosystem. |
| **Web Framework** | `fastapi` + `uvicorn[standard]` | `0.115.6` / `0.32.1` | High-performance ASGI service with automatic OpenAPI/Swagger UI and lifespan hooks. |
| **Agent Framework** | `langchain`, `langchain-core`, `langchain-community` | `1.6.0` / `1.9.4` / `0.4.2` | Standardized `StructuredTool`, `bind_tools`, and `ToolMessage` orchestration. |
| **LLM & GenAI SDK** | `langchain-google-genai`, `google-genai` | `4.6.0` / `3.9.0` | Supports Gemini 3+ `thought_signature` round-tripping in multi-turn function calling. |
| **LLM Model** | Google Gemini (`gemini-3.5-flash-lite`) | Configured in `.env` | Low-latency tool-calling synthesis with active Free Tier quota and reasoning support. |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | `3.3.1` | Fast, local CPU embeddings (`normalize_embeddings=True`) with zero API token cost; Gemini embeddings also supported via config. |
| **Vector Database** | `faiss-cpu` | `1.9.0.post1` | Lightweight local similarity search persisted on disk (`vectorstore/transcripts_faiss/`). |
| **PDF Parsing** | `PyMuPDF` + `pdfplumber` | `1.25.1` / `0.11.4` | Fast text extraction via `fitz` with automatic `pdfplumber` fallback for table-heavy PDFs. |
| **Tabular Processing** | `pandas` + `openpyxl` | `2.2.3` / `3.1.5` | Deterministic parsing of Screener `TCS.xlsx` (`Data Sheet`) and quarterly tables. |
| **HTTP Client** | `httpx` | `0.28.1` | Reliable scraping of Screener.in, PDF downloads, and Yahoo Finance quotes. |
| **Validation** | `pydantic` + `pydantic-settings` | `2.14.4` / `2.16.4` | Strict JSON schema validation for API requests, responses, and `.env` configuration. |
| **Database** | `SQLAlchemy` + `PyMySQL` + MySQL 8.0 | `2.0.36` / `1.1.1` | Strongly typed ORM audit persistence (`LONGTEXT` for large JSON payloads) and automatic DB/table creation. |
| **Testing** | `pytest`, `pytest-asyncio`, `pytest-mock` | `8.3.4` / `0.25.0` / `3.14.0` | Fast offline unit and API integration tests using in-memory SQLite and temp directories. |

---

## Core Tools

### 1. `FinancialDataExtractorTool` (`app/tools/financial_extractor.py`)
- **Input Schema (`FinancialExtractorInput`):**
  - `company: str = "TCS"`
  - `quarters: int = 4` (`ge=1, le=12`)
- **Processing:**
  1. Loads `data/excel/screener_quarterly_results.json` (if present).
  2. Parses Excel workbooks in `data/excel/` (`TCS.xlsx`), specifically extracting `PROFIT & LOSS`, `QUARTERS`, `BALANCE SHEET`, and `CASH FLOW` sections from `Data Sheet`.
  3. Extracts regex-matched metrics from annual report PDFs in `data/reports/` (`revenue`, `net_profit`, `operating_income`, `operating_margin`, `eps`, `cash_flow`, `growth`).
  4. Builds chronological quarterly and annual series, computes missing QoQ/YoY growth percentages, calculates QoQ operating margin delta in basis points (`bps`), and produces a `trend_summary`.
- **Output:** JSON containing `source_files`, `financial_metrics`, `quarterly_series` (last N quarters), `annual_series` (last 4 years), `trend_summary`, `profitability_assessment`, and `annual_reports` metadata.
- **Purpose:** Provides deterministic, auditable financial metrics so the LLM never guesses or calculates numbers from memory.

### 2. `QualitativeAnalysisTool` (`app/tools/qualitative_analysis.py`)
- **Input Schema (`QualitativeAnalysisInput`):**
  - `company: str = "TCS"`
  - `focus_areas: list[str] = []` (optional subset of 10 predefined analytical dimensions)
- **Processing:**
  1. Loads or builds the persisted FAISS index via `get_or_build_vector_store(settings)`.
  2. Runs similarity search (`top_k=6`) across up to 10 analytical queries: `management_sentiment`, `forward_guidance`, `strategic_themes`, `ai_strategy`, `margins`, `deal_pipeline`, `client_demand`, `risks`, `opportunities`, and `industry_outlook`.
  3. Formats retrieved chunks with `[<fiscal_quarter> | <filename> #chunk-<idx>]` citations and derives a keyword-based sentiment signal (`Positive`, `Cautious/Negative`, or `Neutral/Mixed`).
- **Output:** JSON containing `quarters_covered`, `source_transcripts`, `management_sentiment`, `forward_guidance`, `themes`, `ai_strategy`, `margins_outlook`, `deal_pipeline`, `client_demand`, `key_risks`, `key_opportunities`, `industry_outlook`, `analysis_dimensions`, and `supporting_evidence`.
- **Purpose:** Grounds the forecast in verbatim management commentary, deal TCV, AI adoption signals, and risk disclosures across multiple quarters.

### 3. `DocumentCollectorTool` (`app/tools/document_collector.py`)
- **Input Schema (`DocumentCollectorInput`):** `max_transcripts: int = 3` (`ge=1, le=6`)
- **Processing:** Invokes `collect_documents()` to scrape Screener.in, download missing transcript PDFs and quarterly results, update `data/documents_manifest.json`, and return `transcript_inventory()`.
- **Output:** JSON with `collection_report` (downloaded, skipped, errors) and `transcript_inventory` sorted newest quarter first.

### 4. Optional `MarketDataTool` (`app/tools/market_data.py`)
- **Enabled by:** `ENABLE_MARKET_DATA=true` in `.env`.
- **Input Schema (`MarketDataInput`):** `symbol: str = "TCS.NS"`
- **Processing:** Reads cached `top_ratios` (`Market Cap`, `Current Price`, `Stock P/E`, `ROE`, `ROCE`) from `screener_quarterly_results.json` and queries Yahoo Finance chart API (`https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1mo&interval=1d`). Fails soft on network errors.
- **Output:** JSON with `live_quote`, `valuation_ratios`, and `available` flag.

---

## Agent Orchestration and Master Prompts

`ForecastAgent` (`app/agent.py`) uses LangChain's `llm.bind_tools(tools)` loop (`_run_tool_calling_loop`) with `ChatGoogleGenerativeAI`:

1. **Tool Binding & Invocation:** Up to 4 tools (`FinancialDataExtractorTool`, `QualitativeAnalysisTool`, `DocumentCollectorTool`, and optional `MarketDataTool`) are bound to `gemini-3.5-flash-lite`.
2. **Multi-Turn Tool Execution & `thought_signature` Preservation:**
   - Gemini 3+ thinking models attach `__gemini_function_call_thought_signatures__` to tool-call `AIMessage` responses.
   - Using `langchain-google-genai==4.6.0` (backed by `google-genai==3.9.0`), `ForecastAgent` appends the returned `AIMessage` directly to `messages`, executes each requested `StructuredTool`, and appends a `ToolMessage(content=tool_output, tool_call_id=call_id, name=name)`—preserving `thought_signature` and tool attribution across turns.
3. **Final Synthesis:** Once `ai_msg.tool_calls` is empty (or after `agent_max_iterations=6` with a final JSON prompt), `_extract_text_from_output` normalizes string or multi-part Gemini responses and `_parse_json_response` extracts the JSON object.

### Master System Prompt (`app/prompts/forecast_prompt.txt`)

```text
You are a senior equity research analyst and autonomous financial forecasting agent specializing in Tata Consultancy Services (TCS) and the Indian IT services sector.

Your objective is to produce a reasoned, evidence-grounded qualitative business outlook forecast for the upcoming quarter using your specialized tools.

MANDATORY WORKFLOW:
1. Always call `FinancialDataExtractorTool` to obtain multi-quarter quantitative metrics (Revenue/Sales, Net Profit, Operating Profit, Operating Margin %, EPS, Cash Flow, YoY & QoQ growth rates, and margin pressure signals) from Screener quarterly tables, Excel statements, and annual reports.
2. Always call `QualitativeAnalysisTool` to run semantic RAG search across the latest 2–3+ earnings call transcripts stored in FAISS and retrieve quarter-attributed management commentary, forward guidance, deal pipeline/TCV, client demand, AI/cloud initiatives, risks, and opportunities.
3. If `MarketDataTool` is available, you may call it once for supplemental valuation/price context (P/E, Market Cap, 52-week range).
4. Synthesize quantitative financial trends with qualitative transcript evidence to form a coherent, balanced forecast for the upcoming quarter.

STRICT GROUNDING RULES:
- NEVER hallucinate numbers, percentages, deal values, dates, or management quotes that were not returned by your tools.
- Explicitly compare performance across the available recent quarters (e.g., Q3 FY26, Q4 FY26, Q2 FY27 or whatever periods the tools return) and note any revenue acceleration/deceleration or operating margin pressure (in bps / %).
- If evidence is weak or missing for a specific field, state the uncertainty conservatively.
- Set `forecast_direction` to one of: "Positive", "Moderately Positive", "Neutral", "Cautious", "Negative".
- Set `confidence_level` ("Low", "Medium", "High") and `confidence_score` (0.0 to 1.0) based on completeness and consistency of quantitative + transcript evidence.
- Cite specific filenames and fiscal quarters in `data_sources` and `supporting_evidence`.

OUTPUT FORMAT:
Your FINAL answer must be ONLY valid JSON matching this exact schema (no markdown code fences, no commentary before or after):
{
  "company": "<string>",
  "forecast_period": "<string, e.g. Q3 FY27 (Oct-Dec 2026) outlook based on Q3 FY26-Q2 FY27 data>",
  "forecast_direction": "Positive|Moderately Positive|Neutral|Cautious|Negative",
  "forecast_summary": "<3-5 sentence executive summary combining quantitative trends and management outlook>",
  "financial_trends": {
    "revenue": "<multi-quarter revenue & growth trend grounded in tool numbers>",
    "profitability": "<net profit & earnings trend grounded in tool numbers>",
    "operating_margin": "<operating margin % trajectory and margin pressure analysis>",
    "cash_flow": "<operating cash flow / balance sheet strength>"
  },
  "management_outlook": ["<bullet citing quarter/transcript>", "..."],
  "key_risks": ["<bullet>", "..."],
  "key_opportunities": ["<bullet>", "..."],
  "strategic_initiatives": ["<bullet>", "..."],
  "confidence_level": "Low|Medium|High",
  "confidence_score": 0.75,
  "data_sources": ["<filename or source>", "..."],
  "supporting_evidence": ["<[Quarter | filename] concise evidence reference>", "..."]
}

TONE: Institutional equity research — analytical, objective, precise, and free of promotional language.
```

> **Note on Period Phrasing:** The master prompt above uses `"upcoming quarter"` as a generic placeholder. When the agent runs while a fiscal quarter is already underway (for example, on December 13, 2026 during **Q3 FY27**, Oct–Dec 2026, before Q3 results are reported), the latest unreported/in-progress quarter (`Q3 FY27`) serves as the active outlook period.

---

## RAG Architecture and Workflow

The RAG pipeline lives in `app/rag/` and operates over earnings call transcripts in `data/transcripts/`:

1. **Transcript Collection (`app/documents/collector.py`):** Scrapes Screener.in's `#documents` section (`Concalls` list), downloads PDFs, verifies `%PDF` header bytes, and names files `{Quarter}_Earnings_Call_Transcript.pdf`.
2. **Text Extraction & Quarter Tagging (`app/rag/loader.py`, `app/fiscal.py`):** Extracts text using PyMuPDF (`fitz`) with `pdfplumber` fallback. `detect_quarter_from_text()` inspects the first 15,000 characters for exchange cover-letter dates (e.g., `"quarter ended September 30, 2026"` -> `Q2 FY27`) or majority-votes `Qx FYyy` mentions.
3. **Chunking (`app/rag/chunker.py`):** Splits each `Document` via `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""])` and attaches `chunk_index`, `filename`, and `fiscal_quarter` metadata.
4. **Embeddings (`app/rag/embeddings.py`):** Defaults to local CPU `sentence-transformers/all-MiniLM-L6-v2` with normalized embeddings (`normalize_embeddings=True`), cached in memory (`_embeddings_cache`). Also supports `EMBEDDING_PROVIDER=gemini` (`models/gemini-embedding-001`).
5. **FAISS Indexing & Cache Validation (`app/rag/vector_store.py`):** Builds `FAISS.from_documents(chunks, embeddings)` and saves to `vectorstore/transcripts_faiss/`. Stores `vectorstore/source_manifest.json` with each PDF's SHA-256 hash, mtime, size, and `__embedding__` provider/model signature; reuses the persisted index if unchanged, or rebuilds automatically if transcripts or embedding settings change.
6. **Semantic Retrieval & Synthesis (`app/tools/qualitative_analysis.py`):** Executes `similarity_search(..., top_k=6)` across the 10 analytical dimensions and returns formatted citations (`[Quarter | filename #chunk-N]`) for Gemini to synthesize.

---

## Financial Data Extraction Workflow

`FinancialDataExtractorTool` (`app/tools/financial_extractor.py`) follows a strict source-priority hierarchy:

1. **Screener Consolidated Quarterly JSON (`data/excel/screener_quarterly_results.json`):** Primary source for quarterly `Sales`, `Operating Profit`, `OPM %`, `Net Profit`, `EPS in Rs`, and `YoY Sales growth` across 13 historical quarters (`Sep 2023` / `Q2 FY24` through `Sep 2026` / `Q2 FY27`).
2. **Excel Workbook Parsing (`data/excel/TCS.xlsx`):** `_parse_screener_data_sheet()` parses Screener's `Data Sheet` (`PROFIT & LOSS`, `QUARTERS`, `BALANCE SHEET`, `CASH FLOW`) to supply annual operating cash flow (`Cash from Operating Activity`), PBT, depreciation, and fallback quarterly series.
3. **PDF Annual Report Regex Extraction (`data/reports/*.pdf`):** Extracts text via `load_pdf_text()` and applies `FINANCIAL_PATTERNS` regexes for revenue, net profit, operating income/margin, EPS, operating cash flow, and growth.
4. **Quarterly Comparisons & Growth Calculations:**
   - Computes missing `OPM %` as `(operating_profit / revenue) * 100`.
   - Computes `qoq_revenue_growth_pct` and `qoq_net_profit_growth_pct` against `records[i - 1]`.
   - Computes `yoy_revenue_growth_pct` and `yoy_net_profit_growth_pct` against `records[i - 4]`.
   - Computes `margin_change_qoq_bps = round((latest_opm - prev_opm) * 100)` and classifies margin pressure (`Margin compression`, `Margin expansion`, or `Margins broadly stable`).
5. **Missing Data Handling:** Raises `FileNotFoundError` (mapped to HTTP `404`) only when no reports, Excel files, or Screener JSON exist; otherwise populates available fields and emits a `warning` if top-level revenue/profit/operating income are absent.

---

## Guardrails, Validation and Error Handling

- **Strict Pydantic v2 Output Schema (`app/schemas.py`):** `ForecastResponse` enforces required fields, `Literal` enums for `forecast_direction` (`Positive`, `Moderately Positive`, `Neutral`, `Cautious`, `Negative`) and `confidence_level` (`Low`, `Medium`, `High`), and `0.0 <= confidence_score <= 1.0`.
- **Evidence Grounding:** `forecast_prompt.txt` prohibits inventing figures or quotes; quantitative numbers are supplied deterministically by `FinancialDataExtractorTool` and qualitative claims carry `[Quarter | filename #chunk-N]` citations.
- **Tool-Call Iteration Cap:** `_run_tool_calling_loop` caps iterations at `AGENT_MAX_ITERATIONS=6` and forces a final JSON synthesis prompt if the cap is reached.
- **Retry & Fallback Mechanism (`app/agent.py`):**
  - Retries transient agent/LLM failures up to `LLM_MAX_RETRIES=2` (3 total attempts) with linear backoff (`min(2 * attempt, 5)` seconds).
  - If all attempts fail (e.g., API outage or quota exhaustion), `_fallback_forecast()` runs `extract_financial_data()` and `run_qualitative_analysis()` directly and returns a `Low`-confidence (`0.25`) evidence-only `ForecastResponse` tagged with `(fallback)` in `tools_invoked`.
- **Confidence Scoring:** Uses the LLM-assigned `confidence_score` or defaults via `_confidence_score_from_level` (`High: 0.85`, `Medium: 0.65`, `Low: 0.35`).
- **Soft-Fail Infrastructure:** Screener.in scraping failures (`collect_documents`), Yahoo Finance errors (`fetch_market_data`), and temporary MySQL unavailability (`get_db`, `_persist_log`) log warnings and degrade gracefully without crashing the service.

---

## TCS Financial Data Sources and Provenance

All collected documents and metadata are tracked locally in `data/documents_manifest.json` and `vectorstore/source_manifest.json` (both generated at runtime and excluded from Git via `.gitignore`).

### Earnings Call Transcripts (5 Indexed in FAISS)

| Fiscal Quarter | Reporting Period | Filename | Call Month | Source |
|---|---|---|---|---|
| **Q2 FY27** | Jul–Sep 2026 | `Q2_FY27_Earnings_Call_Transcript.pdf` | Oct 2026 | Screener.in -> [BSE Filing](https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=7dc14216-f892-46f1-bf82-5c7b387a83b9.pdf) |
| **Q1 FY27** | Apr–Jun 2026 | `Q1_FY27_Earnings_Call_Transcript.pdf` | Jul 2026 | Screener.in -> [BSE Filing](https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=27523cab-de62-4f78-939a-6d9853bbd060.pdf) |
| **Q4 FY26** | Jan–Mar 2026 | `jan_FY2026_Earnings_Call.pdf` | Apr 2026 *(local filename; text verified as Q4 FY26)* | Local (`data/transcripts/`) |
| **Q3 FY26** | Oct–Dec 2025 | `april_FY2026_Earnings_Call.pdf` | Jan 2026 *(local filename; text verified as Q3 FY26)* | Local (`data/transcripts/`) |
| **Q2 FY26** | Jul–Sep 2025 | `oct_FY2025_Earnings_Call.pdf` | Oct 2025 *(text verified as Q2 FY26)* | Local (`data/transcripts/`) |

### Annual Reports & Tabular Financial Sources

- **Annual Reports (`data/reports/`):** `FY2024_Annual_Report.pdf`, `FY2025_Annual_Report.pdf`, `FY2026_Annual_Report.pdf` (Screener.in discovery also records latest BSE Annual Report links for 2024–2026).
- **Quarterly Results Table:** `data/excel/screener_quarterly_results.json` scraped from `https://www.screener.in/company/TCS/consolidated/#quarters` (`Q2 FY24`–`Q2 FY27`).
- **Excel Workbook:** `data/excel/TCS.xlsx` (`Data Sheet` with multi-year P&L, Quarterly, Balance Sheet, and Cash Flow data).

### Deduplication & Provenance

- Every PDF is hashed with SHA-256 (`sha256_bytes` / `sha256_file`) and tagged with its detected `fiscal_quarter`.
- `DocumentCollector.collect()` skips downloads if either the `expected_quarter`/`detected` quarter or the SHA-256 digest is already present in `documents_manifest.json`.

---

## Installation and Configuration

**Prerequisites:**

- Python 3.10+ (verified on Python 3.12.10)
- MySQL 8.0 running on `localhost:3306`
- Google Gemini API key (Google AI Studio)

### 1. Clone and Create Virtual Environment

```powershell
git clone <your-repository-url>
cd tcs-financial-forecast-agent
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure MySQL 8.0

Ensure MySQL Server 8.0 is running on `localhost:3306`, then create the database and user (note: `app/database.py` also runs `CREATE DATABASE IF NOT EXISTS` and `Base.metadata.create_all()` automatically on startup if the user has privileges):

```sql
CREATE DATABASE IF NOT EXISTS tcs_forecast CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'forecast_user'@'localhost' IDENTIFIED BY '<your_mysql_password>';
GRANT ALL PRIVILEGES ON tcs_forecast.* TO 'forecast_user'@'localhost';
FLUSH PRIVILEGES;
```

### 4. Configure `.env`

Copy `.env.example` to `.env` and populate your credentials:

```powershell
Copy-Item .env.example .env
```

All configuration variables supported by `Settings` (`app/config.py`):

```env
# LLM (Required)
GEMINI_API_KEY=<your_gemini_api_key>
GEMINI_MODEL=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.1
LLM_TIMEOUT_SECONDS=120
LLM_MAX_RETRIES=2
AGENT_MAX_ITERATIONS=6

# MySQL 8.0 (Required for audit logging)
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=forecast_user
MYSQL_PASSWORD=<your_mysql_password>
MYSQL_DATABASE=tcs_forecast
MYSQL_CONNECT_TIMEOUT=5
DB_INIT_ON_STARTUP=true

# Embeddings (HuggingFace local CPU default)
EMBEDDING_PROVIDER=huggingface
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001

# Document Collection & Market Data
SCREENER_COMPANY_URL=https://www.screener.in/company/TCS/consolidated/
AUTO_DOWNLOAD_DOCUMENTS=true
TRANSCRIPTS_TO_DOWNLOAD=3
HTTP_TIMEOUT_SECONDS=60
ENABLE_MARKET_DATA=true
```

---

## How to Run the Application

All commands below assume PowerShell from the repository root (`tcs-financial-forecast-agent/`) with `venv` activated.

### 1. (Optional) Pre-Initialize Database & Collect Documents

```powershell
# Initialize MySQL database and forecast_logs table
.\venv\Scripts\python.exe -c "from app.config import get_settings; from app.database import init_db; init_db(get_settings())"

# Discover & download latest TCS transcripts + quarterly results table from Screener.in
.\venv\Scripts\python.exe -c "from app.config import get_settings; from app.documents.collector import collect_documents; print(collect_documents(get_settings(), max_transcripts=3).to_dict())"
```

### 2. Start the FastAPI Service

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

---

## API Reference and Examples

| Method & Path | Purpose |
|---|---|
| `GET /` | Service metadata and endpoint directory (`ServiceInfoResponse`). |
| `GET /health` | Checks MySQL connectivity, FAISS index readiness, `GEMINI_API_KEY` configuration, embedding provider, and discovered file counts. |
| `POST /documents/collect?max_transcripts=3` | Triggers Screener.in discovery & download (`max_transcripts` between 1 and 6). |
| `POST /forecast` | Runs the LangChain + Gemini forecast agent, validates `ForecastResponse`, and logs to MySQL. |
| `GET /forecasts?limit=20` | Retrieves persisted `forecast_logs` records ordered newest first (`limit` 1–100). |
| `GET /docs` | Interactive OpenAPI / Swagger UI. |

### `GET /health`

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get
```

```json
{
  "status": "healthy",
  "database": "connected",
  "vectorstore": "ready",
  "llm_configured": true,
  "embedding_provider": "huggingface",
  "data_files": {
    "reports": 3,
    "transcripts": 5,
    "excel": 1
  }
}
```

### `POST /documents/collect`

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/documents/collect?max_transcripts=3" -Method Post
```

### `POST /forecast`

**Request Schema (`ForecastRequest`):**

- `company` (`str`, default `"TCS"`, 1–100 chars)
- `query` (`str`, default `DEFAULT_FORECAST_QUERY`, 5–2000 chars)
- `quarters` (`int`, default `3`, 1–8)
- `refresh_documents` (`bool`, default `false`)

```powershell
$body = @{
  company = "TCS"
  query = "Analyze the financial reports and transcripts for the last three quarters and provide a qualitative forecast for the upcoming quarter. Identify key financial trends (revenue growth, margin pressure), summarize management outlook, and highlight significant risks and opportunities."
  quarters = 3
  refresh_documents = $false
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/forecast" -Method Post -ContentType "application/json" -Body $body
```

### `GET /forecasts`

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/forecasts?limit=5" -Method Get
```

Returns a list of `ForecastLogRead` objects (`id`, `company`, `request`, `response`, `status`, `error_message`, `created_at`).

---

## MySQL Database Design and Persistence

Database persistence is implemented in [app/database.py](app/database.py) and [app/models.py](app/models.py) using SQLAlchemy 2.0 + PyMySQL.

### Table: `tcs_forecast.forecast_logs`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | `INTEGER` | `PRIMARY KEY, AUTO_INCREMENT` | Unique audit log ID. |
| `company` | `VARCHAR(100)` | `NOT NULL, DEFAULT 'TCS'` | Target company identifier. |
| `request` | `LONGTEXT` (MySQL) / `TEXT` | `NOT NULL` | JSON-serialized `ForecastRequest`. |
| `response` | `LONGTEXT` (MySQL) / `TEXT` | `NOT NULL` | JSON-serialized `ForecastResponse` (or error payload). |
| `status` | `VARCHAR(32)` | `NOT NULL, DEFAULT 'success'` | `success`, `not_found`, `agent_error`, or `error`. |
| `error_message` | `TEXT` | `NULLABLE` | Error details when status is not `success`. |
| `created_at` | `DATETIME(timezone=True)` | `NOT NULL, DEFAULT CURRENT_TIMESTAMP` | Server-side creation timestamp. |

### Initialization & Retrieval Workflow (Forecast Logs vs. API Access Logs)

- **Scope of MySQL Persistence:** `forecast_logs` records **only** `POST /forecast` executions (incoming request payload, final JSON response or error payload, status, and timestamp) via `_persist_log()` in [app/main.py](app/main.py). General API endpoints (`GET /`, `GET /health`, `GET /forecasts`, `POST /documents/collect`, and `GET /docs`) are **not** stored in MySQL; HTTP access logs are emitted to stdout by Uvicorn, and application diagnostics are written to stdout and `logs/app.log` by [app/utils/logger.py](app/utils/logger.py).
- **Startup Initialization:** During FastAPI `lifespan`, if `DB_INIT_ON_STARTUP=true`, `init_db()` connects to MySQL, creates database `tcs_forecast` (`utf8mb4_unicode_ci`) if missing, and creates `forecast_logs` via `Base.metadata.create_all()`.
- **Audit Retrieval:** `GET /forecasts` queries `ForecastLog` ordered by `id DESC` up to `limit` (returning HTTP `503` if the database is disconnected).

---

## Verified Testing and End-to-End Results

All checks below were executed against the live codebase from the project root:

| Verification Check | Observed Result |
|---|---|
| **Pytest Suite (`.\venv\Scripts\pytest.exe -v`)** | **29 passed, 0 failed, 0 skipped** in `3.10s` across `test_collector.py`, `test_database.py`, `test_financial_extractor.py`, `test_forecast_endpoint.py`, and `test_rag.py`. |
| **Dependency Check (`pip check`)** | `No broken requirements found.` |
| **Gemini 3.5 Multi-Turn Tool Calling (`gemini-3.5-flash-lite`)** | Verified `bind_tools` + `ToolMessage` roundtrip; `AIMessage.additional_kwargs` preserved `__gemini_function_call_thought_signatures__` across turns. |
| **`FinancialDataExtractorTool`** | Executed successfully across `FY2024–FY2026` annual reports, `TCS.xlsx`, and `screener_quarterly_results.json` for `Q4 FY26`, `Q1 FY27`, and `Q2 FY27`. |
| **`QualitativeAnalysisTool` + FAISS** | Loaded `sentence-transformers/all-MiniLM-L6-v2`, reused `vectorstore/transcripts_faiss/`, and retrieved **15** evidence citations across **5** transcripts (`Q2 FY26`–`Q2 FY27`). |
| **MySQL 8.0 Connectivity** | `init_db()` initialized `tcs_forecast` and `forecast_logs`; `SELECT 1` succeeded. |
| **FastAPI `/health` & `/docs`** | Both returned HTTP `200`; `/health` reported `status: "healthy"`, `database: "connected"`, `vectorstore: "ready"`. |
| **Live `POST /forecast`** | Returned HTTP `200` with `tools_invoked: ["FinancialDataExtractorTool", "QualitativeAnalysisTool"]`, `confidence_level: "High"` (`0.85`), and full Gemini synthesis (no fallback). |
| **MySQL Persistence (`GET /forecasts?limit=5`)** | Returned HTTP `200`; confirmed live forecast saved with `id=3`, `company="TCS"`, `status="success"`, matching the returned `ForecastResponse`. |

---

## Sample Live Forecast Outcome

The following output was returned by a live `POST /forecast` request executed on **December 13, 2026** (`quarters=3`, `refresh_documents=false`) using reported historical data from **Q4 FY26 – Q2 FY27** to generate an **in-quarter business outlook for Q3 FY27 (Oct–Dec 2026)**, which was already in progress at the time of execution (`Q2 FY27`, ended September 30, 2026, was the latest reported quarter; the verbatim `forecast_summary` text below reflects the default prompt's phrasing while targeting `Q3 FY27`):

```json
{
  "company": "Tata Consultancy Services Limited (TCS)",
  "forecast_period": "Q3 FY27 (Oct-Dec 2026) outlook based on Q4 FY26 - Q2 FY27 data",
  "forecast_direction": "Moderately Positive",
  "forecast_summary": "TCS demonstrates steady top-line expansion and robust bottom-line resilience, with Q2 FY27 revenue reaching INR 73,188 crore (up 1.26% QoQ and 11% YoY) and net profit rising to INR 13,934 crore. Operating margins remained stable at 26.0% despite wage increments and growth-oriented investments, supported by strong deal closures (TCV of $9.6 billion in Q2 FY27) and surging annualized AI revenues crossing $3.1 billion (>10% of overall revenue). While management flags upcoming H2 headwinds—including seasonal furloughs and ~50 bps dilution from the pending MHP acquisition—the strong deal pipeline, stable overall pricing, and enterprise-wide AI momentum underpin a moderately positive outlook for the upcoming quarter.",
  "financial_trends": {
    "revenue": "Revenue grew steadily from INR 70,698 crore in Q4 FY26 to INR 72,275 crore in Q1 FY27, and reached INR 73,188 crore in Q2 FY27, reflecting consistent sequential growth (1.26% QoQ, 11.0% YoY).",
    "profitability": "Net profit stood at INR 13,784 crore in Q4 FY26, INR 13,420 crore in Q1 FY27 (impacted by wage hikes), and recovered to INR 13,934 crore in Q2 FY27, representing a 3.83% QoQ and 14.86% YoY increase.",
    "operating_margin": "Operating margin stood at 27.0% in Q4 FY26, moderated to 26.0% in Q1 FY27 and Q2 FY27 following annual wage increments and strategic investments in talent and ecosystem capabilities, with management noting stable pricing across portfolios.",
    "cash_flow": "Balance sheet strength remains exceptionally strong, backed by annual operating cash flow of INR 52,094 crore for FY2026 and disciplined capital allocation supporting continuous free cash flow returns to shareholders."
  },
  "management_outlook": [
    "Q2 FY27 Earnings Call: 'Our TCV was at $9.6 billion, our win rates improved, and annualized AI revenue reached $3.1 billion. Opportunity is shifting from isolated use cases to redesigned value chains, governed agentic systems, AI-ready infrastructure, and Human+AI operating models.'",
    "Q2 FY27 Earnings Call: 'Looking ahead into the second half, we anticipate a few headwinds. The acquisition-related dilution, particularly in MHP, is likely to impact by about 50 basis points... normal furlough seasonality and our continued ecosystem investments would be our headwinds.'",
    "Q1 FY27 Earnings Call: 'We remain confident that TCS is well positioned to convert demand into stronger growth as client spending normalizes and AI adoption scales across the enterprise.'"
  ],
  "key_risks": [
    "Seasonal holiday furloughs and operating day softness typical of the December quarter (Q3).",
    "Acquisition-related margin dilution of approximately 50 basis points from the pending MHP transaction.",
    "Macroeconomic and geopolitical uncertainties influencing client discretionary spend discipline, particularly in key verticals like BFSI."
  ],
  "key_opportunities": [
    "Rapid scaling of enterprise AI adoption, with annualized AI revenue having crossed $3.1 billion (>10% of total revenue).",
    "Robust large deal win rates and healthy TCV bookings ($9.6 billion in Q2 FY27), driven by vendor consolidation and cost-optimization demand.",
    "Strategic ecosystem expansions and acquisitions (such as MHP and Porsche partnership) strengthening positioning in AI-powered mobility and engineering."
  ],
  "strategic_initiatives": [
    "Advancing the 'Infrastructure to Intelligence' strategy and deploying proprietary agentic AI control planes for secure enterprise transformation.",
    "Scaling internal AI transformation and embedding AI-driven process mining and automated software engineering across delivery teams.",
    "Disciplined capital allocation balancing shareholder returns with targeted investments in future-ready digital and cloud capabilities."
  ],
  "confidence_level": "High",
  "confidence_score": 0.85,
  "tools_invoked": [
    "FinancialDataExtractorTool",
    "QualitativeAnalysisTool"
  ],
  "data_sources": [
    "screener_quarterly_results.json",
    "TCS.xlsx",
    "Q1_FY27_Earnings_Call_Transcript.pdf",
    "Q2_FY27_Earnings_Call_Transcript.pdf",
    "jan_FY2026_Earnings_Call.pdf"
  ],
  "supporting_evidence": [
    "[Q2 FY27 | Q2_FY27_Earnings_Call_Transcript.pdf #chunk-287] Annualized AI revenue reached $3.1 billion, crossing 10% of overall revenue.",
    "[Q2 FY27 | Q2_FY27_Earnings_Call_Transcript.pdf #chunk-353] Q2 FY27 TCV came in strong at $9.6 billion.",
    "[Screener Quarterly Results] Q2 FY27 revenue of INR 73,188 crore with net profit of INR 13,934 crore and 26.0% operating margin.",
    "[Q2 FY27 | Q2_FY27_Earnings_Call_Transcript.pdf #chunk-318] Management guidance indicating 50 bps MHP acquisition dilution and seasonal furlough headwinds in H2."
  ],
  "generated_at": "2026-12-13T11:13:10.094405Z"
}
```

---

## Limitations, Trade-offs and Future Improvements

- **Screener.in HTML Dependency:** Dynamic document discovery relies on Screener.in's HTML structure (`#documents`, `#quarters`, `#top-ratios`); layout changes on Screener.in would require updating the regex parsers in `app/documents/collector.py`.
- **PDF Regex Fallback vs. Structured Tables:** `FinancialDataExtractorTool` relies primarily on `screener_quarterly_results.json` and `TCS.xlsx` for precision; regex extraction over unstructured PDFs is intentionally conservative and may miss non-standard table layouts.
- **Free Tier Rate Limits:** Gemini Free Tier models enforce per-minute and per-day request limits (`gemini-3.5-flash` hit a 20 req/day cap during testing, motivating `gemini-3.5-flash-lite` + fallback handling).
- **Deprecation Warning in Embeddings:** `app/rag/embeddings.py` uses `langchain_community.embeddings.HuggingFaceEmbeddings`; migrating to `langchain-huggingface` (`langchain_huggingface.HuggingFaceEmbeddings`) will eliminate the LangChain deprecation warning.
- **Future Improvements:** Add quarter-filtered FAISS metadata retrieval (`quarters=N` scoping inside `QualitativeAnalysisTool`), asynchronous tool execution in `ForecastAgent` to reduce end-to-end latency, and a lightweight frontend dashboard or `/forecasts/{id}` detail endpoint.

---

## Disclaimer

This software and any forecasts it generates are provided **strictly for educational, research, and engineering evaluation purposes**. Nothing produced by this application constitutes financial, investment, legal, or tax advice. Always verify financial figures against official BSE/NSE filings and consult a qualified financial advisor before making investment decisions.
