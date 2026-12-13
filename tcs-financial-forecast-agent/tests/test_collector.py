"""Tests for Screener.in document collector, fiscal quarter parser, and MarketDataTool."""

from app.documents.collector import parse_screener_page
from app.fiscal import FiscalQuarter, detect_quarter_from_text
from app.tools.market_data import fetch_market_data


SAMPLE_SCREENER_HTML = """
<section id="top-ratios">
  <span class="name">Market Cap</span><span class="nowrap value">₹ 9,57,563 Cr.</span>
  <span class="name">Current Price</span><span class="nowrap value">₹ 2,647</span>
</section>
<section id="quarters">
  <table>
    <tr><th></th><th>Mar 2026</th><th>Jun 2026</th><th>Sep 2026</th></tr>
    <tr><td>Sales +</td><td>70,698</td><td>72,275</td><td>73,188</td></tr>
    <tr><td>Operating Profit</td><td>19,276</td><td>18,556</td><td>18,815</td></tr>
    <tr><td>OPM %</td><td>27%</td><td>26%</td><td>26%</td></tr>
    <tr><td>Net Profit +</td><td>13,784</td><td>13,420</td><td>13,934</td></tr>
  </table>
</section>
<section id="documents">
  <h3>Concalls</h3>
  <ul>
    <li>
      <div>Oct 2026</div>
      <a href="https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=abc.pdf">Transcript</a>
      <a href="https://www.tcs.com/q2-ppt.pdf">PPT</a>
    </li>
    <li>
      <div>Jul 2026</div>
      <a href="https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=def.pdf">Transcript</a>
    </li>
  </ul>
</section>
"""


class TestFiscalHelpers:
    def test_quarter_mapping(self):
        assert FiscalQuarter.from_call_month(2026, 10).label == "Q2 FY27"
        assert FiscalQuarter.from_call_month(2026, 4).label == "Q4 FY26"
        assert FiscalQuarter.from_period_end(2026, 9).label == "Q2 FY27"

    def test_detect_quarter_from_exchange_cover_letter(self):
        text = (
            "Sub: Transcript of the earnings conference call for the quarter and "
            "year ended March 31, 2026."
        )
        q = detect_quarter_from_text(text)
        assert q is not None
        assert q.label == "Q4 FY26"


class TestScreenerParser:
    def test_parse_screener_page(self):
        snap = parse_screener_page(SAMPLE_SCREENER_HTML, "https://www.screener.in/company/TCS/consolidated/")
        assert len(snap.concalls) == 2
        assert snap.concalls[0].expected_quarter == "Q2 FY27"
        assert snap.concalls[0].transcript_url.endswith("abc.pdf")
        assert snap.quarterly_results["periods"] == ["Mar 2026", "Jun 2026", "Sep 2026"]
        assert snap.quarterly_results["rows"]["Sales"] == [70698.0, 72275.0, 73188.0]
        assert snap.top_ratios["Current Price"] == "₹ 2,647"


class TestMarketDataTool:
    def test_fetch_market_data_graceful(self, test_settings):
        data = fetch_market_data(test_settings, symbol="TCS.NS")
        assert data["symbol"] == "TCS.NS"
        assert "fetched_at" in data
