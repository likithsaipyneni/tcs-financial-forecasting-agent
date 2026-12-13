"""FastAPI application entry point."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import __version__
from app.agent import ForecastAgent, ForecastAgentError, create_forecast_agent
from app.config import Settings, get_settings
from app.database import get_db, get_engine, init_db
from app.documents.collector import collect_documents
from app.models import ForecastLog
from app.rag.loader import discover_files
from app.schemas import (
    DocumentCollectResponse,
    ErrorResponse,
    ForecastLogRead,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    ServiceInfoResponse,
)
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    settings = getattr(app.state, "settings", None) or get_settings()
    setup_logger("tcs_forecast", settings.logs_dir)
    logger.info("Starting TCS Financial Forecast Agent v%s", __version__)

    if settings.db_init_on_startup:
        try:
            init_db(settings)
            logger.info("Database initialized successfully (%s)", settings.mysql_database)
        except Exception as exc:
            logger.warning("Database initialization failed (service running in degraded mode): %s", exc)

    if not hasattr(app.state, "settings") or app.state.settings is None:
        app.state.settings = settings
    if not hasattr(app.state, "agent") or app.state.agent is None:
        app.state.agent = create_forecast_agent(app.state.settings)
    yield
    logger.info("Shutting down TCS Financial Forecast Agent")


app = FastAPI(
    title="TCS Financial Forecast Agent",
    description=(
        "AI-powered qualitative business outlook forecast generator for "
        "Tata Consultancy Services using LangChain tool-calling, Gemini, and FAISS RAG."
    ),
    version=__version__,
    lifespan=lifespan,
)


def get_agent() -> ForecastAgent:
    """FastAPI dependency for the forecast agent."""
    return app.state.agent


def get_app_settings() -> Settings:
    """FastAPI dependency for application settings."""
    return app.state.settings


def _persist_log(
    db: Session | None,
    company: str,
    request_payload: dict,
    response_payload: dict,
    log_status: str,
    error_message: str | None = None,
) -> None:
    """Persist forecast request and response to MySQL, failing soft on DB errors."""
    if db is None:
        logger.warning("Skipping DB log because database session is unavailable")
        return
    try:
        log_entry = ForecastLog(
            company=company,
            request=json.dumps(request_payload, default=str),
            response=json.dumps(response_payload, default=str),
            status=log_status,
            error_message=error_message,
        )
        db.add(log_entry)
        db.commit()
        logger.info("Forecast logged to database (id=%s, status=%s)", log_entry.id, log_status)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to log forecast to database: %s", exc)


@app.get("/", response_model=ServiceInfoResponse)
async def root() -> ServiceInfoResponse:
    """Return service metadata and available endpoints."""
    return ServiceInfoResponse(
        service="TCS Financial Forecast Agent",
        version=__version__,
        description=(
            "Generates qualitative business outlook forecasts for TCS using "
            "dynamic Screener.in document collection, financial extraction, "
            "earnings call RAG analysis, and LangChain Gemini tool-calling."
        ),
        endpoints={
            "health": "GET /health",
            "forecast": "POST /forecast",
            "history": "GET /forecasts",
            "collect_documents": "POST /documents/collect",
            "docs": "/docs",
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Health check covering MySQL database, FAISS vector store, LLM config, and documents."""
    db_status = "unknown"
    try:
        from sqlalchemy import text

        with get_engine(settings).connect() as conn:
            conn.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        db_status = f"disconnected: {exc}"

    vectorstore_path = settings.vectorstore_dir / "transcripts_faiss"
    vectorstore_status = "ready" if vectorstore_path.exists() else "not_built"

    data_files = {
        "reports": len(discover_files(settings.data_reports_dir, (".pdf",))),
        "transcripts": len(discover_files(settings.data_transcripts_dir, (".pdf",))),
        "excel": len(discover_files(settings.data_excel_dir, (".xlsx", ".xls"))),
    }

    overall = "healthy" if db_status == "connected" else "degraded"

    return HealthResponse(
        status=overall,
        database=db_status,
        vectorstore=vectorstore_status,
        llm_configured=bool(settings.gemini_api_key),
        embedding_provider=settings.embedding_provider,
        data_files=data_files,
    )


@app.post(
    "/documents/collect",
    response_model=DocumentCollectResponse,
)
async def trigger_document_collection(
    max_transcripts: int = Query(default=3, ge=1, le=6),
    settings: Settings = Depends(get_app_settings),
) -> DocumentCollectResponse:
    """Discover and download the latest TCS transcripts and quarterly financial table."""
    report = collect_documents(settings, max_transcripts=max_transcripts)
    return DocumentCollectResponse(**report.to_dict())


@app.get("/forecasts", response_model=list[ForecastLogRead])
async def list_forecasts(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session | None = Depends(get_db),
) -> list[ForecastLogRead]:
    """Retrieve persisted forecast request/response history from MySQL."""
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not connected; forecast history unavailable.",
        )
    rows = (
        db.query(ForecastLog)
        .order_by(ForecastLog.id.desc())
        .limit(limit)
        .all()
    )
    return [ForecastLogRead.model_validate(r) for r in rows]


@app.post(
    "/forecast",
    response_model=ForecastResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def generate_forecast(
    request: ForecastRequest,
    db: Session | None = Depends(get_db),
    agent: ForecastAgent = Depends(get_agent),
) -> ForecastResponse:
    """
    Generate a qualitative business outlook forecast for the requested company.

    Workflow: DocumentCollector -> LangChain Agent (FinancialDataExtractorTool +
    QualitativeAnalysisTool + MarketDataTool) -> Pydantic Validation -> MySQL Log.
    """
    request_payload = request.model_dump()
    logger.info("Forecast request received: %s", request_payload)

    try:
        forecast = agent.generate_forecast(
            company=request.company,
            query=request.query,
            quarters=request.quarters,
            refresh_documents=request.refresh_documents,
        )
        response_payload = forecast.model_dump(mode="json")
        _persist_log(
            db=db,
            company=request.company,
            request_payload=request_payload,
            response_payload=response_payload,
            log_status="success",
        )
        return forecast

    except FileNotFoundError as exc:
        logger.warning("Missing documents: %s", exc)
        _persist_log(
            db=db,
            company=request.company,
            request_payload=request_payload,
            response_payload={"error": str(exc)},
            log_status="not_found",
            error_message=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ForecastAgentError as exc:
        logger.error("Agent error: %s", exc)
        _persist_log(
            db=db,
            company=request.company,
            request_payload=request_payload,
            response_payload={"error": str(exc)},
            log_status="agent_error",
            error_message=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected forecast error")
        _persist_log(
            db=db,
            company=request.company,
            request_payload=request_payload,
            response_payload={"error": str(exc)},
            log_status="error",
            error_message=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error during forecast generation: {exc}",
        ) from exc


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Return consistent error JSON for HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error_type": "http_error"},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    """Catch-all handler for unhandled exceptions."""
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": f"Internal server error: {exc}",
            "error_type": "unexpected",
        },
    )
