"""Tests for financial data extraction tool."""

import pytest

from app.tools.financial_extractor import (
    _analyze_profitability,
    _extract_metrics_from_text,
    extract_financial_data,
)


class TestMetricExtraction:
    """Unit tests for regex-based metric extraction."""

    def test_extract_revenue_and_profit(self):
        text = (
            "Revenue from operations: INR 240,000 crore. "
            "Net Profit: INR 45,000 crore. Operating Margin: 25.5%."
        )
        metrics = _extract_metrics_from_text(text)
        assert "revenue" in metrics
        assert "net_profit" in metrics
        assert metrics["operating_margin"]["value"] == "25.5"

    def test_extract_eps_and_cash_flow(self):
        text = (
            "Earnings per share: 123.45. "
            "Net cash flow from operating activities: INR 40,000 crore."
        )
        metrics = _extract_metrics_from_text(text)
        assert metrics["eps"]["value"] == "123.45"
        assert "cash_flow" in metrics

    def test_profitability_assessment(self):
        metrics = {
            "net_profit": {"value": "45000", "unit": "crore"},
            "operating_margin": {"value": "25.5", "unit": "%"},
        }
        result = _analyze_profitability(metrics)
        assert "45000" in result
        assert "25.5" in result


class TestFinancialExtractor:
    """Integration tests for financial extraction pipeline."""

    def test_extract_from_report_pdf(
        self, test_settings, sample_report_pdf, sample_excel
    ):
        result = extract_financial_data(test_settings, company="TCS")
        assert result["company"] == "TCS"
        assert "FY2025_Annual_Report.pdf" in result["source_files"]["reports"]
        assert "TCS.xlsx" in result["source_files"]["excel"]
        assert result["financial_metrics"]["revenue"] is not None

    def test_missing_documents_raises(self, test_settings):
        with pytest.raises(FileNotFoundError, match="No financial source documents"):
            extract_financial_data(test_settings)

    def test_auto_discovers_all_pdfs(self, test_settings, sample_report_pdf):
        import fitz

        second = test_settings.data_reports_dir / "FY2024_Annual_Report.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Revenue: INR 200,000 crore")
        doc.save(str(second))
        doc.close()

        result = extract_financial_data(test_settings)
        assert len(result["source_files"]["reports"]) == 2
