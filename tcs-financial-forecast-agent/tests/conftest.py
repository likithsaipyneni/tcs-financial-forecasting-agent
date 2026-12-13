"""Pytest configuration and shared fixtures."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database import Base, get_db
from app.main import app, get_agent, get_app_settings
from app.schemas import ForecastResponse


@pytest.fixture
def project_root() -> Path:
    """Return project root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def test_settings(project_root: Path, tmp_path: Path) -> Settings:
    """Create isolated test settings with temporary directories."""
    data_dir = tmp_path / "data"
    reports = data_dir / "reports"
    transcripts = data_dir / "transcripts"
    excel = data_dir / "excel"
    for d in (reports, transcripts, excel):
        d.mkdir(parents=True)

    return Settings(
        GEMINI_API_KEY="test-key",
        MYSQL_HOST="localhost",
        MYSQL_PORT=3306,
        MYSQL_USER="test",
        MYSQL_PASSWORD="test",
        MYSQL_DATABASE="test_db",
        DATABASE_URL="sqlite://",
        db_init_on_startup=False,
        project_root=project_root,
        data_reports_dir=reports,
        data_transcripts_dir=transcripts,
        data_excel_dir=excel,
        vectorstore_dir=tmp_path / "vectorstore",
        logs_dir=tmp_path / "logs",
        prompts_dir=project_root / "app" / "prompts",
    )


@pytest.fixture
def sample_report_pdf(test_settings: Settings) -> Path:
    """Create a minimal PDF annual report for testing."""
    import fitz

    pdf_path = test_settings.data_reports_dir / "FY2025_Annual_Report.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "TCS Annual Report FY2025\n"
        "Revenue from operations: INR 240,000 crore\n"
        "Net Profit: INR 45,000 crore\n"
        "Operating Margin: 25.5%\n"
        "Earnings per share: 123.45\n"
        "Net cash flow from operating activities: INR 40,000 crore\n"
        "Revenue growth: 8.5%",
    )
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_transcript_pdf(test_settings: Settings) -> Path:
    """Create a minimal PDF earnings transcript for testing."""
    import fitz

    pdf_path = test_settings.data_transcripts_dir / "Q3_FY2026_Earnings_Call.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "TCS Q3 FY2026 Earnings Call Transcript\n"
        "Management expressed confident outlook on AI-led growth.\n"
        "Forward guidance suggests steady revenue growth next quarter.\n"
        "Deal pipeline remains strong with large deal momentum.\n"
        "Client demand in BFSI shows robust spending.\n"
        "Risks include macro uncertainty and wage inflation.\n"
        "Opportunities in generative AI and cloud transformation.",
    )
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_excel(test_settings: Settings) -> Path:
    """Create a sample Excel financial file."""
    import pandas as pd

    excel_path = test_settings.data_excel_dir / "TCS.xlsx"
    df = pd.DataFrame(
        {
            "Metric": ["Revenue", "Net Profit", "Operating Margin"],
            "Value": ["240000 crore", "45000 crore", "25.5%"],
        }
    )
    df.to_excel(excel_path, index=False, engine="openpyxl")
    return excel_path


@pytest.fixture
def mock_forecast_response() -> ForecastResponse:
    """Sample validated forecast response."""
    return ForecastResponse(
        company="TCS",
        forecast_period="FY2027 outlook",
        forecast_summary="TCS is positioned for steady growth driven by AI and cloud.",
        financial_trends={
            "revenue": "Steady growth trend",
            "profitability": "Strong net profit trajectory",
            "operating_margin": "Stable margins around 25%",
            "cash_flow": "Healthy operating cash flow",
        },
        management_outlook=["Confident on AI-led demand"],
        key_risks=["Macro uncertainty"],
        key_opportunities=["Generative AI adoption"],
        strategic_initiatives=["AI and cloud investments"],
        confidence_level="Medium",
        supporting_evidence=["FY2025 Annual Report", "Q3 FY2026 Earnings Call"],
    )


@pytest.fixture
def test_db(test_settings: Settings):
    """In-memory SQLite database for API tests."""
    import app.database as db_module

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    prev_engine = db_module._engine
    prev_session_local = db_module._SessionLocal
    db_module._engine = engine
    db_module._SessionLocal = TestingSessionLocal

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestingSessionLocal
    finally:
        app.dependency_overrides.clear()
        db_module._engine = prev_engine if prev_engine is not None else None
        db_module._SessionLocal = prev_session_local if prev_session_local is not None else None
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def client(test_db, test_settings: Settings, mock_forecast_response: ForecastResponse):
    """FastAPI test client with mocked agent and database."""
    mock_agent = MagicMock()
    mock_agent.generate_forecast.return_value = mock_forecast_response

    app.dependency_overrides[get_app_settings] = lambda: test_settings
    app.dependency_overrides[get_agent] = lambda: mock_agent
    app.state.settings = test_settings
    app.state.agent = mock_agent

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    app.state.agent = None
    app.state.settings = None
