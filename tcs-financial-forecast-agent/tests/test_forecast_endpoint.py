"""Tests for FastAPI forecast, health, and history endpoints."""

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agent import ForecastAgentError
from app.main import app, get_agent, get_app_settings


class TestRootAndHealth:
    """Tests for service info and health endpoints."""

    def test_root_endpoint(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "TCS Financial Forecast Agent"
        assert "forecast" in data["endpoints"]
        assert "history" in data["endpoints"]

    def test_health_endpoint(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "data_files" in data
        assert "llm_configured" in data


class TestForecastEndpoint:
    """Tests for POST /forecast and GET /forecasts."""

    def test_forecast_success(self, client: TestClient):
        response = client.post("/forecast", json={"company": "TCS"})
        assert response.status_code == 200
        data = response.json()
        assert data["company"] == "TCS"
        assert "forecast_summary" in data
        assert "financial_trends" in data
        assert "operating_margin" in data["financial_trends"]
        assert data["confidence_level"] in ("Low", "Medium", "High")
        assert 0.0 <= data["confidence_score"] <= 1.0

        # Verify request & response were logged and retrievable via GET /forecasts
        hist = client.get("/forecasts")
        assert hist.status_code == 200
        logs = hist.json()
        assert len(logs) >= 1
        assert logs[0]["company"] == "TCS"
        assert logs[0]["status"] == "success"

    def test_forecast_default_company(self, client: TestClient):
        response = client.post("/forecast", json={})
        assert response.status_code == 200
        assert response.json()["company"] == "TCS"

    def test_forecast_empty_company_rejected(self, client: TestClient):
        response = client.post("/forecast", json={"company": "   "})
        assert response.status_code == 422

    def test_forecast_missing_documents(self, test_settings, test_db):
        mock_agent = MagicMock()
        mock_agent.generate_forecast.side_effect = FileNotFoundError(
            "No financial source documents found."
        )
        app.dependency_overrides[get_app_settings] = lambda: test_settings
        app.dependency_overrides[get_agent] = lambda: mock_agent
        app.state.settings = test_settings
        app.state.agent = mock_agent

        try:
            with TestClient(app) as client:
                response = client.post("/forecast", json={"company": "TCS"})
                assert response.status_code == 404
                assert "No financial source documents" in response.json()["detail"]
        finally:
            app.dependency_overrides.clear()
            app.state.settings = None
            app.state.agent = None

    def test_forecast_agent_error(self, test_settings, test_db):
        mock_agent = MagicMock()
        mock_agent.generate_forecast.side_effect = ForecastAgentError("Gemini API failure")
        app.dependency_overrides[get_app_settings] = lambda: test_settings
        app.dependency_overrides[get_agent] = lambda: mock_agent
        app.state.settings = test_settings
        app.state.agent = mock_agent

        try:
            with TestClient(app) as client:
                response = client.post("/forecast", json={"company": "TCS"})
                assert response.status_code == 503
        finally:
            app.dependency_overrides.clear()
            app.state.settings = None
            app.state.agent = None

    def test_response_schema_fields(self, client: TestClient):
        response = client.post("/forecast", json={"company": "TCS"})
        data = response.json()
        required_fields = [
            "company",
            "forecast_period",
            "forecast_direction",
            "forecast_summary",
            "financial_trends",
            "management_outlook",
            "key_risks",
            "key_opportunities",
            "strategic_initiatives",
            "confidence_level",
            "confidence_score",
            "tools_invoked",
            "data_sources",
            "supporting_evidence",
            "generated_at",
        ]
        for field in required_fields:
            assert field in data
