"""Pydantic v2 schemas for API requests, forecast responses, and audit logs."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_FORECAST_QUERY = (
    "Analyze the financial reports and earnings call transcripts for the last three "
    "quarters and provide a qualitative forecast for the upcoming quarter. Identify "
    "key financial trends (revenue growth, margin pressure), summarize management's "
    "stated outlook, and highlight significant risks and opportunities."
)


class ForecastRequest(BaseModel):
    """Incoming forecast generation request."""

    company: str = Field(default="TCS", min_length=1, max_length=100)
    query: str = Field(
        default=DEFAULT_FORECAST_QUERY,
        min_length=5,
        max_length=2000,
        description="Analytical forecasting instruction for the agent",
    )
    quarters: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of recent quarters of transcripts/financials to analyze",
    )
    refresh_documents: bool = Field(
        default=False,
        description="If true, re-fetch latest filings from Screener.in before forecasting",
    )

    @field_validator("company")
    @classmethod
    def normalize_company(cls, value: str) -> str:
        """Normalize company name for consistent processing."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("company must not be empty")
        return cleaned


class FinancialTrends(BaseModel):
    """Structured financial trend summary."""

    revenue: str = ""
    profitability: str = ""
    operating_margin: str = ""
    cash_flow: str = ""


class ForecastResponse(BaseModel):
    """Structured qualitative business outlook forecast."""

    company: str
    forecast_period: str
    forecast_direction: Literal[
        "Positive", "Moderately Positive", "Neutral", "Cautious", "Negative"
    ] = "Neutral"
    forecast_summary: str
    financial_trends: FinancialTrends
    management_outlook: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
    key_opportunities: list[str] = Field(default_factory=list)
    strategic_initiatives: list[str] = Field(default_factory=list)
    confidence_level: Literal["Low", "Medium", "High"] = "Medium"
    confidence_score: float = Field(default=0.6, ge=0.0, le=1.0)
    tools_invoked: list[str] = Field(default_factory=list)
    data_sources: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    database: str
    vectorstore: str
    llm_configured: bool
    embedding_provider: str
    data_files: dict[str, int]


class ServiceInfoResponse(BaseModel):
    """Root endpoint service metadata."""

    service: str
    version: str
    description: str
    endpoints: dict[str, str]


class ForecastLogRead(BaseModel):
    """Read model for forecast log entries."""

    id: int
    company: str
    request: str
    response: str
    status: str
    error_message: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class DocumentCollectResponse(BaseModel):
    """Response for POST /documents/collect."""

    source_url: str
    attempted: bool
    success: bool
    downloaded: list[dict[str, Any]] = Field(default_factory=list)
    skipped: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    quarterly_results_saved: bool = False


class ErrorResponse(BaseModel):
    """Standard error response envelope."""

    detail: str
    error_type: str = "error"
