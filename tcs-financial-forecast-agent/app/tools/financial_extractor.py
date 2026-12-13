"""Financial data extraction from quarterly results, Excel workbooks, and PDF reports.

Combines three deterministic, auditable data sources (no LLM number guessing):
  1. `screener_quarterly_results.json` (scraped dynamically from Screener.in)
  2. Excel workbooks in `data/excel/` (e.g. Screener `TCS.xlsx` `Data Sheet` / `Quarters`)
  3. PDF annual/quarterly reports in `data/reports/` (PyMuPDF / pdfplumber + regex)

Computes multi-quarter trends (QoQ / YoY revenue & net profit growth, operating margin
trajectory and margin pressure in bps) and preserves exact source attribution.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.config import Settings
from app.fiscal import FiscalQuarter, parse_month_year
from app.rag.loader import discover_files, load_pdf_text
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

FINANCIAL_PATTERNS: dict[str, list[str]] = {
    "revenue": [
        r"revenue(?:\s+from\s+operations)?[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
        r"total\s+income[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
    ],
    "net_profit": [
        r"net\s+profit[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
        r"profit\s+after\s+tax[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
    ],
    "operating_income": [
        r"operating\s+(?:income|profit)[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
        r"profit\s+before\s+(?:exceptional\s+items\s+and\s+)?tax[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
    ],
    "operating_margin": [
        r"operating\s+(?:profit\s+)?margin[:\s]+(\d+(?:\.\d+)?)\s*%",
    ],
    "eps": [
        r"earnings\s+per\s+share[:\s]+(?:INR|Rs\.?|₹)?\s*(\d+(?:\.\d+)?)",
        r"\beps\b[:\s]+(?:INR|Rs\.?|₹)?\s*(\d+(?:\.\d+)?)",
    ],
    "cash_flow": [
        r"(?:net\s+)?cash\s+flow\s+from\s+operating\s+activities[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
        r"operating\s+cash\s+flow[:\s]+(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(crore|cr|million|bn|billion)?",
    ],
    "growth": [
        r"(?:revenue|top\s*line)\s+growth[:\s]+([+-]?\d+(?:\.\d+)?)\s*%",
        r"(?:yoy|year[- ]on[- ]year)\s+growth[:\s]+([+-]?\d+(?:\.\d+)?)\s*%",
    ],
}


class FinancialExtractorInput(BaseModel):
    """Input schema for FinancialDataExtractorTool."""

    company: str = Field(default="TCS", description="Target company name (e.g. TCS)")
    quarters: int = Field(
        default=4,
        ge=1,
        le=12,
        description="Number of recent quarters to include in trend comparison",
    )


def _extract_metrics_from_text(text: str) -> dict[str, Any]:
    """Extract financial metrics from unstructured text using regex patterns."""
    text_lower = text.lower()
    metrics: dict[str, Any] = {}

    for metric, patterns in FINANCIAL_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                value = match.group(1).replace(",", "").strip(".")
                unit = match.group(2) if match.lastindex and match.lastindex >= 2 else ""
                metrics[metric] = {"value": value, "unit": unit or "unspecified"}
                break

    return metrics


def _analyze_profitability(metrics: dict[str, Any]) -> str:
    """Derive a concise profitability assessment from extracted metrics."""
    net_profit = metrics.get("net_profit")
    operating_margin = metrics.get("operating_margin")

    if net_profit and operating_margin:
        return (
            f"Net profit of {net_profit['value']} {net_profit.get('unit', '')} "
            f"with operating margin at {operating_margin['value']}%"
        )
    if net_profit:
        return f"Net profit reported at {net_profit['value']} {net_profit.get('unit', '')}"
    if operating_margin:
        return f"Operating margin at {operating_margin['value']}%"
    return "Profitability indicators not clearly extracted from available documents"


def _to_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(",", "").replace("%", "").strip()
    if not s or s in ("-", "—", "nan", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _format_period(raw: Any) -> tuple[str, str | None]:
    """Normalize a Excel/JSON period header to ('Mon YYYY', 'Qx FYxx')."""
    if isinstance(raw, (datetime, pd.Timestamp)):
        label = raw.strftime("%b %Y")
        try:
            fq = FiscalQuarter.from_period_end(raw.year, raw.month).label
        except ValueError:
            fq = None
        return label, fq
    text = str(raw).strip()
    my = parse_month_year(text)
    if my and my[1] in (3, 6, 9, 12):
        return text, FiscalQuarter.from_period_end(*my).label
    return text, None


def _parse_screener_data_sheet(df: pd.DataFrame) -> dict[str, Any]:
    """Parse Screener.in's structured `Data Sheet` into annual, quarterly, and cash-flow tables."""
    sections: dict[str, dict[str, Any]] = {}
    section_starts: list[tuple[int, str]] = []

    for idx, row in df.iterrows():
        cell0 = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        upper = cell0.upper()
        if upper in ("PROFIT & LOSS", "QUARTERS", "BALANCE SHEET", "CASH FLOW:"):
            section_starts.append((int(idx), upper.rstrip(":")))

    for pos, (start_idx, sec_name) in enumerate(section_starts):
        end_idx = section_starts[pos + 1][0] if pos + 1 < len(section_starts) else len(df)
        sub = df.iloc[start_idx + 1 : end_idx].dropna(how="all")
        if sub.empty:
            continue

        # Locate the "Report Date" header row.
        header_row = None
        for _, r in sub.iterrows():
            if str(r.iloc[0]).strip().lower() == "report date":
                header_row = r
                break
        if header_row is None:
            continue

        col_indices = [i for i in range(1, len(header_row)) if pd.notna(header_row.iloc[i])]
        periods: list[str] = []
        fiscal_quarters: list[str | None] = []
        for ci in col_indices:
            p_label, fq_label = _format_period(header_row.iloc[ci])
            periods.append(p_label)
            fiscal_quarters.append(fq_label)

        rows_dict: dict[str, list[float | None]] = {}
        for _, r in sub.iterrows():
            metric_name = str(r.iloc[0]).strip() if pd.notna(r.iloc[0]) else ""
            if not metric_name or metric_name.lower() == "report date":
                continue
            rows_dict[metric_name] = [_to_float(r.iloc[ci]) for ci in col_indices]

        sections[sec_name] = {
            "periods": periods,
            "fiscal_quarters": fiscal_quarters,
            "rows": rows_dict,
        }

    return sections


def _parse_excel_financials(excel_path: Path) -> dict[str, Any]:
    """Parse financial data from an Excel workbook (supports Screener Data Sheet + generic sheets)."""
    try:
        sheets_raw = pd.read_excel(excel_path, sheet_name=None, header=None, engine="openpyxl")
    except Exception as exc:
        logger.warning("Failed to read Excel %s: %s", excel_path.name, exc)
        return {"error": str(exc), "filename": excel_path.name}

    summary: dict[str, Any] = {"filename": excel_path.name, "sheets": {}, "structured": {}}

    if "Data Sheet" in sheets_raw:
        summary["structured"] = _parse_screener_data_sheet(sheets_raw["Data Sheet"])

    try:
        sheets = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl")
    except Exception:
        sheets = {}

    for sheet_name, df in sheets.items():
        if sheet_name == "Data Sheet":
            continue
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        sheet_data: dict[str, Any] = {
            "columns": [str(c) for c in df.columns.tolist()],
            "row_count": len(df),
            "sample_rows": df.head(10).fillna("").astype(str).to_dict(orient="records"),
            "extracted_metrics": _extract_metrics_from_text(df.to_string().lower()),
        }
        summary["sheets"][sheet_name] = sheet_data

    return summary


def _build_quarterly_series(
    screener_json: dict[str, Any] | None,
    excel_analyses: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Build a chronological list of quarterly financial records from Screener JSON or Excel."""
    source_label: str | None = None
    periods: list[str] = []
    fqs: list[str | None] = []
    rows: dict[str, list[float | None]] = {}

    if screener_json and screener_json.get("rows"):
        periods = screener_json.get("periods", [])
        fqs = screener_json.get("fiscal_quarters", [])
        rows = screener_json.get("rows", {})
        source_label = screener_json.get("source", "screener_quarterly_results.json")
    else:
        for ex in excel_analyses:
            q_sec = ex.get("structured", {}).get("QUARTERS")
            if q_sec and q_sec.get("rows"):
                periods = q_sec.get("periods", [])
                fqs = q_sec.get("fiscal_quarters", [])
                rows = q_sec.get("rows", {})
                source_label = f"{ex['filename']} (Data Sheet -> Quarters)"
                break

    if not periods:
        return [], None

    def _get(keys: tuple[str, ...], idx: int) -> float | None:
        for k in keys:
            for row_k, vals in rows.items():
                if row_k.strip().lower() == k.lower() and idx < len(vals):
                    return vals[idx]
        return None

    records: list[dict[str, Any]] = []
    for idx, period in enumerate(periods):
        sales = _get(("Sales", "Revenue"), idx)
        op_profit = _get(("Operating Profit",), idx)
        opm = _get(("OPM %",), idx)
        if opm is None and sales and op_profit is not None and sales > 0:
            opm = round((op_profit / sales) * 100, 2)
        net_profit = _get(("Net Profit", "Net profit"), idx)
        eps = _get(("EPS in Rs", "EPS"), idx)
        yoy_sales = _get(("YoY Sales growth",), idx)

        rec: dict[str, Any] = {
            "period": period,
            "fiscal_quarter": fqs[idx] if idx < len(fqs) else None,
            "revenue_inr_crore": sales,
            "operating_profit_inr_crore": op_profit,
            "operating_margin_pct": opm,
            "net_profit_inr_crore": net_profit,
            "eps_inr": eps,
            "yoy_revenue_growth_pct": yoy_sales,
            "source": source_label,
        }
        records.append(rec)

    # Compute QoQ and YoY growth where missing.
    for i, rec in enumerate(records):
        if i > 0:
            prev = records[i - 1]
            if rec["revenue_inr_crore"] and prev["revenue_inr_crore"]:
                rec["qoq_revenue_growth_pct"] = round(
                    ((rec["revenue_inr_crore"] - prev["revenue_inr_crore"]) / prev["revenue_inr_crore"]) * 100,
                    2,
                )
            if rec["net_profit_inr_crore"] and prev["net_profit_inr_crore"]:
                rec["qoq_net_profit_growth_pct"] = round(
                    ((rec["net_profit_inr_crore"] - prev["net_profit_inr_crore"]) / prev["net_profit_inr_crore"]) * 100,
                    2,
                )
        if i >= 4:
            yoy_prev = records[i - 4]
            if rec["yoy_revenue_growth_pct"] is None and rec["revenue_inr_crore"] and yoy_prev["revenue_inr_crore"]:
                rec["yoy_revenue_growth_pct"] = round(
                    ((rec["revenue_inr_crore"] - yoy_prev["revenue_inr_crore"]) / yoy_prev["revenue_inr_crore"]) * 100,
                    2,
                )
            if rec["net_profit_inr_crore"] and yoy_prev["net_profit_inr_crore"]:
                rec["yoy_net_profit_growth_pct"] = round(
                    ((rec["net_profit_inr_crore"] - yoy_prev["net_profit_inr_crore"]) / yoy_prev["net_profit_inr_crore"]) * 100,
                    2,
                )

    return records, source_label


def _build_annual_series(excel_analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract annual P&L and Cash Flow summary from Excel `Data Sheet`."""
    for ex in excel_analyses:
        pl = ex.get("structured", {}).get("PROFIT & LOSS")
        cf = ex.get("structured", {}).get("CASH FLOW")
        if not pl or not pl.get("periods"):
            continue
        periods = pl["periods"]
        rows = pl["rows"]
        cf_rows = cf.get("rows", {}) if cf else {}
        cf_periods = cf.get("periods", []) if cf else []

        records: list[dict[str, Any]] = []
        for idx, period in enumerate(periods):
            sales = rows.get("Sales", [None] * len(periods))[idx]
            net_profit = rows.get("Net profit", [None] * len(periods))[idx]
            pbt = rows.get("Profit before tax", [None] * len(periods))[idx]
            dep = rows.get("Depreciation", [None] * len(periods))[idx]
            interest = rows.get("Interest", [None] * len(periods))[idx]
            ebit = (pbt + interest) if (pbt is not None and interest is not None) else None
            op_cash = None
            if period in cf_periods:
                c_idx = cf_periods.index(period)
                op_cash = cf_rows.get("Cash from Operating Activity", [None] * len(cf_periods))[c_idx]
            records.append(
                {
                    "period": period,
                    "revenue_inr_crore": sales,
                    "net_profit_inr_crore": net_profit,
                    "operating_cash_flow_inr_crore": op_cash,
                    "pbt_inr_crore": pbt,
                    "depreciation_inr_crore": dep,
                    "ebit_approx_inr_crore": ebit,
                    "source": f"{ex['filename']} (Data Sheet)",
                }
            )
        return records[-4:]
    return []


def _summarize_trends(
    quarterly: list[dict[str, Any]],
    annual: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute quantitative trend summary and margin pressure indicators."""
    if not quarterly:
        return {"status": "insufficient_quarterly_series"}

    latest = quarterly[-1]
    prev = quarterly[-2] if len(quarterly) >= 2 else None
    margin_change_qoq_bps = None
    if prev and latest.get("operating_margin_pct") is not None and prev.get("operating_margin_pct") is not None:
        margin_change_qoq_bps = round((latest["operating_margin_pct"] - prev["operating_margin_pct"]) * 100)

    margins = [q["operating_margin_pct"] for q in quarterly if q.get("operating_margin_pct") is not None]
    margin_pressure = "unknown"
    if margin_change_qoq_bps is not None:
        if margin_change_qoq_bps <= -50:
            margin_pressure = f"Margin compression ({margin_change_qoq_bps} bps QoQ)"
        elif margin_change_qoq_bps >= 50:
            margin_pressure = f"Margin expansion (+{margin_change_qoq_bps} bps QoQ)"
        else:
            margin_pressure = f"Margins broadly stable ({margin_change_qoq_bps:+d} bps QoQ)"

    return {
        "latest_quarter": latest.get("fiscal_quarter") or latest.get("period"),
        "latest_revenue_inr_crore": latest.get("revenue_inr_crore"),
        "latest_net_profit_inr_crore": latest.get("net_profit_inr_crore"),
        "latest_operating_margin_pct": latest.get("operating_margin_pct"),
        "qoq_revenue_growth_pct": latest.get("qoq_revenue_growth_pct"),
        "yoy_revenue_growth_pct": latest.get("yoy_revenue_growth_pct"),
        "qoq_net_profit_growth_pct": latest.get("qoq_net_profit_growth_pct"),
        "yoy_net_profit_growth_pct": latest.get("yoy_net_profit_growth_pct"),
        "margin_range_pct": [min(margins), max(margins)] if margins else None,
        "margin_pressure_signal": margin_pressure,
        "latest_annual_operating_cash_flow_inr_crore": (
            annual[-1].get("operating_cash_flow_inr_crore") if annual else None
        ),
    }


def extract_financial_data(
    settings: Settings,
    company: str = "TCS",
    quarters: int = 4,
) -> dict[str, Any]:
    """
    Extract structured multi-quarter financial metrics from all available sources.

    Raises:
        FileNotFoundError: If no financial source documents exist at all.
    """
    reports_dir = settings.data_reports_dir
    excel_dir = settings.data_excel_dir

    report_files = discover_files(reports_dir, (".pdf",))
    excel_files = discover_files(excel_dir, (".xlsx", ".xls"))

    screener_json: dict[str, Any] | None = None
    if settings.quarterly_results_path.exists():
        try:
            screener_json = json.loads(settings.quarterly_results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.warning("Could not parse %s: %s", settings.quarterly_results_path.name, exc)

    if not report_files and not excel_files and not screener_json:
        raise FileNotFoundError(
            f"No financial source documents found. Add PDF reports to {reports_dir}, "
            f"Excel files to {excel_dir}, or run document collection."
        )

    report_analyses: list[dict[str, Any]] = []
    combined_metrics: dict[str, Any] = {}

    for report_path in report_files:
        try:
            text = load_pdf_text(report_path)
            metrics = _extract_metrics_from_text(text)
            for k, v in metrics.items():
                combined_metrics.setdefault(k, v)
            report_analyses.append(
                {
                    "filename": report_path.name,
                    "doc_type": "annual_report",
                    "metrics": metrics,
                    "text_length": len(text),
                    "excerpt": text[:1200],
                }
            )
        except ValueError as exc:
            logger.error("Skipping report %s: %s", report_path.name, exc)
            report_analyses.append({"filename": report_path.name, "error": str(exc)})

    excel_analyses: list[dict[str, Any]] = []
    for excel_path in excel_files:
        excel_data = _parse_excel_financials(excel_path)
        excel_analyses.append(excel_data)
        for sheet in excel_data.get("sheets", {}).values():
            for key, value in sheet.get("extracted_metrics", {}).items():
                combined_metrics.setdefault(key, value)

    full_quarterly, quarterly_source = _build_quarterly_series(screener_json, excel_analyses)
    recent_quarterly = full_quarterly[-quarters:] if full_quarterly else []
    annual_series = _build_annual_series(excel_analyses)
    trend_summary = _summarize_trends(recent_quarterly, annual_series)

    # Populate top-level financial_metrics from the authoritative quarterly/annual series first,
    # falling back to regex extraction from PDFs/generic Excel sheets.
    if recent_quarterly:
        latest = recent_quarterly[-1]
        if latest.get("revenue_inr_crore") is not None:
            combined_metrics["revenue"] = {
                "value": str(latest["revenue_inr_crore"]),
                "unit": "INR crore",
                "period": latest.get("fiscal_quarter") or latest.get("period"),
                "source": quarterly_source,
            }
        if latest.get("net_profit_inr_crore") is not None:
            combined_metrics["net_profit"] = {
                "value": str(latest["net_profit_inr_crore"]),
                "unit": "INR crore",
                "period": latest.get("fiscal_quarter") or latest.get("period"),
                "source": quarterly_source,
            }
        if latest.get("operating_profit_inr_crore") is not None:
            combined_metrics["operating_income"] = {
                "value": str(latest["operating_profit_inr_crore"]),
                "unit": "INR crore",
                "period": latest.get("fiscal_quarter") or latest.get("period"),
                "source": quarterly_source,
            }
        if latest.get("operating_margin_pct") is not None:
            combined_metrics["operating_margin"] = {
                "value": str(latest["operating_margin_pct"]),
                "unit": "%",
                "period": latest.get("fiscal_quarter") or latest.get("period"),
                "source": quarterly_source,
            }
        if latest.get("eps_inr") is not None:
            combined_metrics["eps"] = {
                "value": str(latest["eps_inr"]),
                "unit": "INR",
                "period": latest.get("fiscal_quarter") or latest.get("period"),
                "source": quarterly_source,
            }
        if latest.get("yoy_revenue_growth_pct") is not None:
            combined_metrics["growth"] = {
                "value": str(latest["yoy_revenue_growth_pct"]),
                "unit": "% YoY",
                "period": latest.get("fiscal_quarter") or latest.get("period"),
                "source": quarterly_source,
            }

    if "cash_flow" not in combined_metrics and annual_series:
        latest_cf = annual_series[-1].get("operating_cash_flow_inr_crore")
        if latest_cf is not None:
            combined_metrics["cash_flow"] = {
                "value": str(latest_cf),
                "unit": "INR crore",
                "period": annual_series[-1]["period"],
                "source": annual_series[-1]["source"],
            }

    result: dict[str, Any] = {
        "company": company,
        "source_files": {
            "reports": [p.name for p in report_files],
            "excel": [p.name for p in excel_files],
            "screener_quarterly_table": settings.quarterly_results_path.name if screener_json else None,
        },
        "financial_metrics": {
            "revenue": combined_metrics.get("revenue"),
            "net_profit": combined_metrics.get("net_profit"),
            "operating_income": combined_metrics.get("operating_income"),
            "operating_margin": combined_metrics.get("operating_margin"),
            "eps": combined_metrics.get("eps"),
            "cash_flow": combined_metrics.get("cash_flow"),
            "growth": combined_metrics.get("growth"),
        },
        "quarterly_series": recent_quarterly,
        "annual_series": annual_series,
        "trend_summary": trend_summary,
        "profitability_assessment": _analyze_profitability(combined_metrics),
        "annual_reports": report_analyses,
    }

    if not any(result["financial_metrics"].get(k) for k in ("revenue", "net_profit", "operating_income")):
        result["warning"] = (
            "Limited structured metrics extracted. Raw document excerpts are "
            "included for downstream qualitative analysis."
        )

    return result


def create_financial_extractor_tool(settings: Settings) -> StructuredTool:
    """Create the FinancialDataExtractorTool LangChain StructuredTool."""

    def _run(company: str = "TCS", quarters: int = 4) -> str:
        data = extract_financial_data(settings, company=company, quarters=quarters)
        return json.dumps(data, indent=2, default=str)

    return StructuredTool.from_function(
        func=_run,
        name="FinancialDataExtractorTool",
        description=(
            "Extract multi-quarter and annual financial metrics (Revenue, Net Profit, "
            "Operating Profit, Operating Margin %, EPS, Cash Flow, YoY & QoQ growth, "
            "and margin pressure signals) from Screener quarterly results, Excel "
            "workbooks, and annual report PDFs. Returns grounded JSON with source citations."
        ),
        args_schema=FinancialExtractorInput,
    )
