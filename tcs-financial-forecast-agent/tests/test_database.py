"""Tests for MySQL forecast logging."""

import json

from app.models import ForecastLog


class TestDatabaseLogging:
    """Tests for forecast_logs table persistence."""

    def test_log_forecast_request_response(self, test_db):
        SessionLocal = test_db
        session = SessionLocal()

        request_data = {"company": "TCS"}
        response_data = {
            "company": "TCS",
            "forecast_period": "FY2027",
            "forecast_summary": "Test summary",
            "financial_trends": {
                "revenue": "Growing",
                "profitability": "Strong",
                "operating_margin": "Stable",
                "cash_flow": "Healthy",
            },
            "management_outlook": ["Positive"],
            "key_risks": ["Macro"],
            "key_opportunities": ["AI"],
            "strategic_initiatives": ["Cloud"],
            "confidence_level": "Medium",
            "supporting_evidence": ["Report"],
        }

        log_entry = ForecastLog(
            request=json.dumps(request_data),
            response=json.dumps(response_data),
        )
        session.add(log_entry)
        session.commit()

        saved = session.query(ForecastLog).first()
        assert saved is not None
        assert saved.id is not None
        assert json.loads(saved.request)["company"] == "TCS"
        assert json.loads(saved.response)["forecast_summary"] == "Test summary"
        assert saved.created_at is not None

        session.close()

    def test_multiple_logs(self, test_db):
        SessionLocal = test_db
        session = SessionLocal()

        for i in range(3):
            session.add(
                ForecastLog(
                    request=json.dumps({"company": "TCS", "seq": i}),
                    response=json.dumps({"seq": i}),
                )
            )
        session.commit()

        count = session.query(ForecastLog).count()
        assert count == 3
        session.close()
