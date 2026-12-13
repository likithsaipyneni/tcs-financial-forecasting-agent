"""LangChain tool-calling Financial Forecast Agent."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import ValidationError

from app.config import Settings
from app.documents.collector import collect_documents
from app.rag.loader import discover_files
from app.schemas import DEFAULT_FORECAST_QUERY, ForecastResponse
from app.tools.document_collector import create_document_collector_tool
from app.tools.financial_extractor import (
    create_financial_extractor_tool,
    extract_financial_data,
)
from app.tools.market_data import create_market_data_tool
from app.tools.qualitative_analysis import (
    create_qualitative_analysis_tool,
    run_qualitative_analysis,
)
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class ForecastAgentError(Exception):
    """Base exception for forecast agent failures."""


def _extract_text_from_output(raw_output: Any) -> str:
    """Normalize LangChain/Gemini output (str or list of content parts) to text."""
    if isinstance(raw_output, str):
        return raw_output
    if isinstance(raw_output, list):
        parts: list[str] = []
        for item in raw_output:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(raw_output)


def _confidence_score_from_level(level: str) -> float:
    return {"High": 0.85, "Medium": 0.65, "Low": 0.35}.get(level, 0.5)


class ForecastAgent:
    """
    LangChain tool-calling agent orchestrating:
      - FinancialDataExtractorTool
      - QualitativeAnalysisTool (FAISS RAG)
      - MarketDataTool (optional)
      - DocumentCollectorTool
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._llm: ChatGoogleGenerativeAI | None = None

    def _load_system_prompt(self) -> str:
        """Load the master agent prompt from disk."""
        prompt_path = self.settings.prompts_dir / "forecast_prompt.txt"
        if not prompt_path.exists():
            raise ForecastAgentError(f"Forecast prompt not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8")

    def _get_llm(self) -> ChatGoogleGenerativeAI:
        """Lazy-initialize Gemini chat model."""
        if self._llm is None:
            if not self.settings.gemini_api_key:
                raise ForecastAgentError(
                    "GEMINI_API_KEY is not configured. Set it in your .env file."
                )
            try:
                self._llm = ChatGoogleGenerativeAI(
                    model=self.settings.gemini_model,
                    google_api_key=self.settings.gemini_api_key,
                    temperature=self.settings.llm_temperature,
                    timeout=self.settings.llm_timeout_seconds,
                    max_retries=self.settings.llm_max_retries,
                )
            except Exception as exc:
                raise ForecastAgentError(
                    f"Failed to initialize Gemini model: {exc}"
                ) from exc
        return self._llm

    def _build_tools(self) -> list[StructuredTool]:
        """Build the specialized LangChain tools exposed to the agent."""
        tools: list[StructuredTool] = [
            create_financial_extractor_tool(self.settings),
            create_qualitative_analysis_tool(self.settings),
            create_document_collector_tool(self.settings),
        ]
        if self.settings.enable_market_data:
            tools.append(create_market_data_tool(self.settings))
        return tools

    def _parse_json_response(self, raw_text: str) -> dict[str, Any]:
        """Extract and parse JSON from the agent's final output."""
        text = raw_text.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.S)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError as exc:
                    raise ForecastAgentError(
                        f"Agent returned invalid JSON: {exc}. Raw: {text[:400]}"
                    ) from exc
            raise ForecastAgentError(
                f"Agent did not return valid JSON. Raw: {text[:400]}"
            )

    def _validate_forecast(
        self,
        data: dict[str, Any],
        tools_invoked: list[str],
    ) -> ForecastResponse:
        """Validate agent output against Pydantic schema and attach execution metadata."""
        data = dict(data)
        if tools_invoked:
            data["tools_invoked"] = tools_invoked
        if "confidence_score" not in data or data["confidence_score"] is None:
            data["confidence_score"] = _confidence_score_from_level(
                data.get("confidence_level", "Medium")
            )
        try:
            return ForecastResponse.model_validate(data)
        except ValidationError as exc:
            raise ForecastAgentError(f"Forecast validation failed: {exc}") from exc

    def _ensure_documents(self, quarters: int, refresh_documents: bool) -> None:
        """Auto-collect documents on demand when missing or refresh is requested."""
        existing_transcripts = discover_files(self.settings.data_transcripts_dir, (".pdf",))
        if refresh_documents or (
            self.settings.auto_download_documents and len(existing_transcripts) < quarters
        ):
            logger.info(
                "Running document collector (refresh=%s, existing_transcripts=%d, target=%d)",
                refresh_documents,
                len(existing_transcripts),
                quarters,
            )
            collect_documents(
                self.settings,
                max_transcripts=max(quarters, self.settings.transcripts_to_download),
            )

    def _run_tool_calling_loop(
        self,
        llm: ChatGoogleGenerativeAI,
        tools: list[StructuredTool],
        system_prompt: str,
        user_input: str,
    ) -> tuple[str, list[str]]:
        """
        Execute a LangChain `bind_tools` loop with explicit `ToolMessage(name=...)`
        so Gemini function_response messages always include the tool name.
        """
        tool_map = {t.name: t for t in tools}
        llm_with_tools = llm.bind_tools(tools)
        messages: list[Any] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_input),
        ]
        tools_invoked: list[str] = []

        for _ in range(self.settings.agent_max_iterations):
            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                return _extract_text_from_output(ai_msg.content), tools_invoked

            for tc in tool_calls:
                name = tc["name"]
                args = tc.get("args") or {}
                call_id = tc.get("id") or name
                tools_invoked.append(name)

                tool_obj = tool_map.get(name)
                if tool_obj is None:
                    tool_output = json.dumps({"error": f"Unknown tool: {name}"})
                else:
                    logger.info("Invoking tool %s with args=%s", name, args)
                    try:
                        tool_output = str(tool_obj.invoke(args))
                    except FileNotFoundError:
                        raise
                    except Exception as exc:
                        tool_output = json.dumps({"error": f"{name} failed: {exc}"})

                messages.append(
                    ToolMessage(
                        content=tool_output,
                        tool_call_id=call_id,
                        name=name,
                    )
                )

        # If max_iterations reached after tool calls, ask once for final JSON.
        messages.append(
            HumanMessage(
                content="Return ONLY the final ForecastResponse JSON now based on the tool outputs above."
            )
        )
        final_msg = llm.invoke(messages)
        return _extract_text_from_output(final_msg.content), tools_invoked

    def _fallback_forecast(
        self,
        company: str,
        quarters: int,
        error: str,
    ) -> ForecastResponse:
        """Build a conservative evidence-only fallback forecast if LLM invocation fails."""
        financial_data = extract_financial_data(self.settings, company=company, quarters=quarters)
        qualitative_data = run_qualitative_analysis(self.settings, company=company)

        metrics = financial_data.get("financial_metrics", {})
        trends = financial_data.get("trend_summary", {})
        revenue = metrics.get("revenue")
        operating_margin = metrics.get("operating_margin")
        cash_flow = metrics.get("cash_flow")

        sources = list(
            dict.fromkeys(
                (financial_data.get("source_files", {}).get("reports") or [])
                + (financial_data.get("source_files", {}).get("excel") or [])
                + (qualitative_data.get("source_transcripts") or [])
            )
        )

        return ForecastResponse(
            company=company,
            forecast_period="Near-term outlook (evidence-only fallback; LLM unavailable)",
            forecast_direction="Neutral",
            forecast_summary=(
                f"Automated evidence-only fallback forecast for {company}. "
                f"LLM synthesis failed ({error}). Quantitative and RAG evidence were "
                f"still extracted from {len(sources)} source documents."
            ),
            financial_trends={
                "revenue": (
                    f"Latest revenue: {revenue['value']} {revenue.get('unit', '')} "
                    f"(QoQ: {trends.get('qoq_revenue_growth_pct')}%, "
                    f"YoY: {trends.get('yoy_revenue_growth_pct')}%)"
                    if revenue
                    else "Insufficient revenue data extracted"
                ),
                "profitability": financial_data.get(
                    "profitability_assessment", "Insufficient profitability data"
                ),
                "operating_margin": (
                    f"{operating_margin['value']}% ({trends.get('margin_pressure_signal', '')})"
                    if operating_margin
                    else "Not available"
                ),
                "cash_flow": (
                    f"{cash_flow['value']} {cash_flow.get('unit', '')}"
                    if cash_flow
                    else "Not available"
                ),
            },
            management_outlook=qualitative_data.get("forward_guidance", [])[:5],
            key_risks=qualitative_data.get("key_risks", [])[:5],
            key_opportunities=qualitative_data.get("key_opportunities", [])[:5],
            strategic_initiatives=qualitative_data.get("themes", [])[:5],
            confidence_level="Low",
            confidence_score=0.25,
            tools_invoked=["FinancialDataExtractorTool (fallback)", "QualitativeAnalysisTool (fallback)"],
            data_sources=sources,
            supporting_evidence=qualitative_data.get("supporting_evidence", [])[:10],
        )

    def generate_forecast(
        self,
        company: str = "TCS",
        query: str = DEFAULT_FORECAST_QUERY,
        quarters: int = 3,
        refresh_documents: bool = False,
    ) -> ForecastResponse:
        """
        Execute the LangChain tool-calling agent workflow and return a validated forecast.

        Raises:
            FileNotFoundError: When required source documents are missing.
            ForecastAgentError: When configuration or validation fails unrecoverably.
        """
        logger.info("Starting tool-calling forecast for %s (quarters=%d)", company, quarters)
        self._ensure_documents(quarters=quarters, refresh_documents=refresh_documents)

        system_prompt = self._load_system_prompt()
        llm = self._get_llm()
        tools = self._build_tools()

        user_input = (
            f"Target Company: {company}\n"
            f"Requested Quarters Window: last {quarters} quarters\n"
            f"Task: {query}\n\n"
            "Call FinancialDataExtractorTool and QualitativeAnalysisTool (and MarketDataTool "
            "if helpful), then return ONLY the final ForecastResponse JSON."
        )

        attempts = max(1, self.settings.llm_max_retries + 1)
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                raw_text, tools_invoked = self._run_tool_calling_loop(
                    llm=llm,
                    tools=tools,
                    system_prompt=system_prompt,
                    user_input=user_input,
                )
                logger.info("Agent completed using tools: %s", tools_invoked)

                parsed = self._parse_json_response(raw_text)
                forecast = self._validate_forecast(parsed, tools_invoked=tools_invoked)
                logger.info("Forecast generated and validated (confidence=%s)", forecast.confidence_level)
                return forecast

            except FileNotFoundError:
                raise
            except Exception as exc:
                last_error = exc
                logger.warning("Agent attempt %d/%d failed: %s", attempt, attempts, exc)
                if attempt < attempts:
                    time.sleep(min(2 * attempt, 5))

        logger.error("All %d agent attempts failed; falling back to direct evidence", attempts)
        return self._fallback_forecast(
            company=company,
            quarters=quarters,
            error=str(last_error),
        )


def create_forecast_agent(settings: Settings | None = None) -> ForecastAgent:
    """Factory function for ForecastAgent instances."""
    from app.config import get_settings

    return ForecastAgent(settings or get_settings())
