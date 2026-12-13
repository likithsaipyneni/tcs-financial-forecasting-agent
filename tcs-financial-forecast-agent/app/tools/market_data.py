"""Optional MarketDataTool for live stock price and valuation context."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.config import Settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1mo&interval=1d"


class MarketDataInput(BaseModel):
    """Input schema for MarketDataTool."""

    symbol: str = Field(default="TCS.NS", description="NSE/BSE ticker symbol (e.g. TCS.NS)")


def fetch_market_data(settings: Settings, symbol: str = "TCS.NS") -> dict[str, Any]:
    """
    Fetch live stock quote / valuation snapshot for TCS.

    Combines Screener.in top ratios (if cached) with Yahoo Finance quote API.
    Fails soft if network is unavailable so it never blocks forecast generation.
    """
    result: dict[str, Any] = {
        "symbol": symbol,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "live_quote": None,
        "valuation_ratios": {},
        "available": False,
    }

    if settings.quarterly_results_path.exists():
        try:
            cached = json.loads(settings.quarterly_results_path.read_text(encoding="utf-8"))
            if cached.get("top_ratios"):
                result["valuation_ratios"] = cached["top_ratios"]
                result["ratios_source"] = cached.get("source_url")
                result["available"] = True
        except Exception as exc:
            logger.debug("Could not read cached top ratios: %s", exc)

    try:
        resp = httpx.get(
            YAHOO_CHART_URL.format(symbol=symbol),
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        meta = payload["chart"]["result"][0]["meta"]
        price = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        change_pct = (
            round(((price - prev_close) / prev_close) * 100, 2)
            if price is not None and prev_close
            else None
        )
        result["live_quote"] = {
            "currency": meta.get("currency", "INR"),
            "exchange": meta.get("exchangeName"),
            "current_price": price,
            "previous_close": prev_close,
            "change_pct": change_pct,
            "fifty_two_week_high": meta.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": meta.get("fiftyTwoWeekLow"),
            "source": "Yahoo Finance (live)",
        }
        result["available"] = True
    except Exception as exc:
        logger.info("Live Yahoo Finance quote unavailable (%s); using cached ratios if any", exc)
        result["live_quote_error"] = str(exc)

    return result


def create_market_data_tool(settings: Settings) -> StructuredTool:
    """Create the optional MarketDataTool LangChain StructuredTool."""

    def _run(symbol: str = "TCS.NS") -> str:
        return json.dumps(fetch_market_data(settings, symbol=symbol), indent=2, default=str)

    return StructuredTool.from_function(
        func=_run,
        name="MarketDataTool",
        description=(
            "Optional tool: fetch live TCS stock price, 52-week range, and valuation "
            "ratios (Market Cap, P/E, ROE, ROCE) as supplemental market context."
        ),
        args_schema=MarketDataInput,
    )
