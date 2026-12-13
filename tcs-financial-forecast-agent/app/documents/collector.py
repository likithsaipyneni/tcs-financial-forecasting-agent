"""Automatic discovery and download of TCS financial documents.

Source: the public Screener.in company page (https://www.screener.in/company/TCS/consolidated/),
which aggregates official exchange filings (BSE/NSE) and TCS investor-relations links.

What the collector does:
  1. Fetches the company page and parses, *dynamically* (no hardcoded document URLs):
       - the "Concalls" list  -> earnings-call transcript links per quarter
       - the "Quarterly Results" table -> Sales, Operating Profit, OPM %, Net Profit, EPS per quarter
       - the "Annual reports" list -> annual-report links (recorded, optionally downloaded)
       - the top-ratio box (current price, market cap, P/E) -> used by MarketDataTool
  2. Downloads the most recent N transcripts that are not already present locally.
  3. Validates every download (PDF magic bytes, extractable text), computes SHA-256,
     detects the fiscal quarter from the document text, de-duplicates by hash *and*
     by quarter, and records provenance in `data/documents_manifest.json`.
  4. Fails soft: if the network/source is unavailable, previously collected or manually
     placed documents are used and the failure is reported, never hidden.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx

from app.config import Settings
from app.fiscal import FiscalQuarter, detect_quarter_from_text, parse_month_year
from app.rag.loader import load_pdf_text
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


# --------------------------------------------------------------------------- models
@dataclass
class ConcallLink:
    call_month: str  # as displayed, e.g. "Oct 2026"
    transcript_url: str | None
    presentation_url: str | None
    expected_quarter: str | None  # inferred from call month (verified later from text)


@dataclass
class ScreenerSnapshot:
    source_url: str
    fetched_at: str
    concalls: list[ConcallLink] = field(default_factory=list)
    annual_reports: list[dict[str, str]] = field(default_factory=list)
    quarterly_results: dict[str, Any] = field(default_factory=dict)
    top_ratios: dict[str, str] = field(default_factory=dict)


@dataclass
class CollectionReport:
    source_url: str
    attempted: bool
    success: bool
    downloaded: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    quarterly_results_saved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- parsing
def _clean(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def _section(page: str, section_id: str) -> str:
    start = page.find(f'id="{section_id}"')
    if start < 0:
        return ""
    end = page.find("<section", start + 10)
    return page[start: end if end > 0 else len(page)]


def parse_concalls(page: str, base_url: str) -> list[ConcallLink]:
    """Parse the Concalls list from the Documents section."""
    docs = _section(page, "documents")
    idx = docs.find("Concalls")
    if idx < 0:
        return []
    block = docs[idx:]
    results: list[ConcallLink] = []
    for li in re.findall(r"<li[^>]*>(.*?)</li>", block, re.S):
        month_match = re.search(r"<div[^>]*>\s*([A-Z][a-z]{2}\s+\d{4})\s*</div>", li)
        if not month_match:
            continue
        call_month = month_match.group(1)
        transcript = re.search(r'<a[^>]+href="([^"]+)"[^>]*>\s*Transcript\s*</a>', li, re.S)
        ppt = re.search(r'<a[^>]+href="([^"]+)"[^>]*>\s*PPT\s*</a>', li, re.S)
        parsed = parse_month_year(call_month)
        expected = FiscalQuarter.from_call_month(*parsed).label if parsed else None
        results.append(
            ConcallLink(
                call_month=call_month,
                transcript_url=urljoin(base_url, html_lib.unescape(transcript.group(1))) if transcript else None,
                presentation_url=urljoin(base_url, html_lib.unescape(ppt.group(1))) if ppt else None,
                expected_quarter=expected,
            )
        )
    return results


def parse_annual_reports(page: str, base_url: str) -> list[dict[str, str]]:
    docs = _section(page, "documents")
    reports = []
    for href, label in re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', docs, re.S):
        text = _clean(label)
        m = re.match(r"Financial Year (\d{4})|Annual Report (\d{4})", text)
        if m:
            reports.append({"label": text, "year": m.group(1) or m.group(2), "url": urljoin(base_url, html_lib.unescape(href))})
    return reports


def _to_number(value: str) -> float | None:
    v = value.replace(",", "").replace("%", "").replace("₹", "").strip()
    if v in ("", "-", "—"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_quarterly_results(page: str) -> dict[str, Any]:
    """Parse the Quarterly Results table into {periods, rows{metric: [values]}} (₹ crore)."""
    sec = _section(page, "quarters")
    table_end = sec.find("</table>")
    sec = sec[: table_end if table_end > 0 else len(sec)]
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", sec, re.S)
    if not rows:
        return {}
    header = [_clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[0], re.S)]
    periods = header[1:]
    data: dict[str, list[float | None]] = {}
    for row in rows[1:]:
        cells = [_clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
        if len(cells) < 2:
            continue
        name = cells[0].replace("+", "").strip()
        if not name or name.lower() == "raw pdf":
            continue
        data[name] = [_to_number(c) for c in cells[1:]]

    quarters = []
    for p in periods:
        my = parse_month_year(p)
        quarters.append(FiscalQuarter.from_period_end(*my).label if my and my[1] in (3, 6, 9, 12) else None)
    return {"periods": periods, "fiscal_quarters": quarters, "rows": data, "unit": "INR crore"}


def parse_top_ratios(page: str) -> dict[str, str]:
    sec = _section(page, "top-ratios") or page[page.find('id="top-ratios"'):][:5000]
    ratios = {}
    for name, value in re.findall(
        r'<span class="name">\s*(.*?)\s*</span>.*?<span class="nowrap value">(.*?)</span>', sec, re.S
    ):
        ratios[_clean(name)] = _clean(value)
    return ratios


def parse_screener_page(page: str, source_url: str) -> ScreenerSnapshot:
    return ScreenerSnapshot(
        source_url=source_url,
        fetched_at=datetime.now(timezone.utc).isoformat(),
        concalls=parse_concalls(page, source_url),
        annual_reports=parse_annual_reports(page, source_url),
        quarterly_results=parse_quarterly_results(page),
        top_ratios=parse_top_ratios(page),
    )


# --------------------------------------------------------------------------- manifest
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_documents_manifest(settings: Settings) -> dict[str, Any]:
    path = settings.documents_manifest_path
    if not path.exists():
        return {"documents": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Corrupt documents manifest; starting fresh")
        return {"documents": {}}


def save_documents_manifest(settings: Settings, manifest: dict[str, Any]) -> None:
    settings.documents_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    settings.documents_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def register_local_documents(settings: Settings, manifest: dict[str, Any]) -> dict[str, Any]:
    """Add manually placed PDFs to the manifest (hash + detected quarter), keyed by filename."""
    docs = manifest.setdefault("documents", {})
    for doc_type, directory in (
        ("transcript", settings.data_transcripts_dir),
        ("annual_report", settings.data_reports_dir),
    ):
        if not directory.exists():
            continue
        present = {p.name for p in directory.glob("*.pdf")}
        for name in [n for n, d in docs.items() if d.get("doc_type") == doc_type and n not in present]:
            docs.pop(name)  # file removed from disk
        for pdf in sorted(directory.glob("*.pdf")):
            digest = sha256_file(pdf)
            entry = docs.get(pdf.name)
            if entry and entry.get("sha256") == digest:
                continue
            quarter = None
            if doc_type == "transcript":
                try:
                    q = detect_quarter_from_text(load_pdf_text(pdf))
                    quarter = q.label if q else None
                except ValueError as exc:
                    logger.warning("Could not read %s: %s", pdf.name, exc)
            docs[pdf.name] = {
                "doc_type": doc_type,
                "path": str(pdf.relative_to(settings.data_dir)),
                "sha256": digest,
                "size_bytes": pdf.stat().st_size,
                "fiscal_quarter": quarter,
                "source": (entry or {}).get("source", "local"),
                "source_url": (entry or {}).get("source_url"),
                "registered_at": datetime.now(timezone.utc).isoformat(),
            }
    return manifest


def transcript_inventory(settings: Settings) -> list[dict[str, Any]]:
    """Return transcripts known to the manifest, newest quarter first, one per quarter."""
    manifest = register_local_documents(settings, load_documents_manifest(settings))
    save_documents_manifest(settings, manifest)
    by_quarter: dict[str, dict[str, Any]] = {}
    for name, entry in manifest["documents"].items():
        if entry.get("doc_type") != "transcript":
            continue
        q = entry.get("fiscal_quarter") or f"UNKNOWN:{name}"
        by_quarter.setdefault(q, {"filename": name, **entry})

    def sort_key(item: dict[str, Any]):
        try:
            fq = FiscalQuarter.parse(item.get("fiscal_quarter") or "")
            return (1, fq.fy, fq.q)
        except ValueError:
            return (0, 0, 0)

    return sorted(by_quarter.values(), key=sort_key, reverse=True)


# --------------------------------------------------------------------------- collector
class DocumentCollector:
    """Discovers and downloads TCS documents from the configured source page."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._client = client

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                headers={"User-Agent": USER_AGENT, "Referer": "https://www.screener.in/"},
                follow_redirects=True,
                timeout=self.settings.http_timeout_seconds,
            )
        return self._client

    def fetch_snapshot(self) -> ScreenerSnapshot:
        url = self.settings.screener_company_url
        resp = self._http().get(url)
        resp.raise_for_status()
        return parse_screener_page(resp.text, url)

    def save_quarterly_results(self, snapshot: ScreenerSnapshot) -> bool:
        if not snapshot.quarterly_results.get("rows"):
            return False
        payload = {
            "source": "Screener.in Quarterly Results (consolidated, compiled from exchange filings)",
            "source_url": snapshot.source_url + "#quarters",
            "fetched_at": snapshot.fetched_at,
            "top_ratios": snapshot.top_ratios,
            **snapshot.quarterly_results,
        }
        self.settings.quarterly_results_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings.quarterly_results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return True

    def _download_pdf(self, url: str) -> bytes:
        resp = self._http().get(url, headers={"Accept": "application/pdf,*/*"})
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            raise ValueError(f"Response is not a PDF (content-type={resp.headers.get('content-type')})")
        return resp.content

    def collect(self, max_transcripts: int | None = None) -> CollectionReport:
        """Discover and download the latest transcripts plus the quarterly results table."""
        limit = max_transcripts or self.settings.transcripts_to_download
        report = CollectionReport(source_url=self.settings.screener_company_url, attempted=True, success=False)
        manifest = register_local_documents(self.settings, load_documents_manifest(self.settings))
        docs = manifest["documents"]
        known_hashes = {d["sha256"]: name for name, d in docs.items()}
        known_quarters = {
            d.get("fiscal_quarter"): name for name, d in docs.items() if d.get("doc_type") == "transcript"
        }

        try:
            snapshot = self.fetch_snapshot()
        except Exception as exc:  # network / HTTP / parsing failures are reported, not raised
            report.errors.append(f"Could not fetch document source: {exc}")
            logger.warning("Document discovery failed: %s", exc)
            save_documents_manifest(self.settings, manifest)
            return report

        report.quarterly_results_saved = self.save_quarterly_results(snapshot)
        manifest["last_discovery"] = {
            "source_url": snapshot.source_url,
            "fetched_at": snapshot.fetched_at,
            "concalls_found": len(snapshot.concalls),
            "annual_reports_found": len(snapshot.annual_reports),
            "latest_annual_reports": snapshot.annual_reports[:3],
        }

        self.settings.data_transcripts_dir.mkdir(parents=True, exist_ok=True)
        collected_quarters: set[str] = set()
        for call in snapshot.concalls:
            if len(collected_quarters) >= limit:
                break
            if not call.transcript_url:
                report.skipped.append({"call_month": call.call_month, "reason": "no transcript link"})
                continue
            if call.expected_quarter in known_quarters:
                collected_quarters.add(call.expected_quarter)
                report.skipped.append(
                    {"quarter": call.expected_quarter, "reason": "already present", "file": known_quarters[call.expected_quarter]}
                )
                continue
            try:
                content = self._download_pdf(call.transcript_url)
            except Exception as exc:
                report.errors.append(f"{call.call_month} transcript download failed: {exc}")
                continue

            digest = sha256_bytes(content)
            if digest in known_hashes:
                report.skipped.append({"call_month": call.call_month, "reason": "duplicate sha256", "file": known_hashes[digest]})
                continue

            tmp = self.settings.data_transcripts_dir / f".download_{digest[:12]}.pdf"
            tmp.write_bytes(content)
            try:
                text = load_pdf_text(tmp)
            except ValueError as exc:
                tmp.unlink(missing_ok=True)
                report.errors.append(f"{call.call_month} transcript has no extractable text: {exc}")
                continue
            detected = detect_quarter_from_text(text)
            quarter = detected.label if detected else call.expected_quarter
            if quarter in known_quarters or quarter in collected_quarters:
                tmp.unlink(missing_ok=True)
                report.skipped.append({"call_month": call.call_month, "quarter": quarter, "reason": "quarter already collected"})
                collected_quarters.add(quarter)
                continue

            filename = f"{(quarter or call.call_month).replace(' ', '_')}_Earnings_Call_Transcript.pdf"
            final = self.settings.data_transcripts_dir / filename
            tmp.replace(final)
            entry = {
                "doc_type": "transcript",
                "path": str(final.relative_to(self.settings.data_dir)),
                "sha256": digest,
                "size_bytes": len(content),
                "fiscal_quarter": quarter,
                "quarter_detection": "document_text" if detected else "call_month",
                "call_month": call.call_month,
                "source": "screener.in -> exchange filing",
                "source_url": call.transcript_url,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            }
            docs[filename] = entry
            known_hashes[digest] = filename
            known_quarters[quarter] = filename
            collected_quarters.add(quarter)
            report.downloaded.append({"file": filename, **entry})
            logger.info("Downloaded %s (%s) sha256=%s", filename, quarter, digest[:12])

        save_documents_manifest(self.settings, manifest)
        report.success = not report.errors or bool(report.downloaded) or bool(collected_quarters)
        return report


def collect_documents(settings: Settings, max_transcripts: int | None = None) -> CollectionReport:
    """Convenience wrapper used by the API and CLI."""
    return DocumentCollector(settings).collect(max_transcripts)
