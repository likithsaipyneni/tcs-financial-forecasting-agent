"""Qualitative analysis of earnings call transcripts via FAISS RAG."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.documents import Document
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.config import Settings
from app.rag.vector_store import get_or_build_vector_store, similarity_search
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

ANALYSIS_QUERIES: dict[str, str] = {
    "management_sentiment": "management sentiment tone confidence outlook earnings call",
    "forward_guidance": "forward guidance revenue growth margin outlook next quarter fiscal year",
    "strategic_themes": "strategic themes digital transformation cloud AI automation",
    "ai_strategy": "artificial intelligence generative AI AI strategy investments",
    "margins": "operating margin profitability pricing cost optimization headwinds",
    "deal_pipeline": "deal pipeline TCV bookings large deals client wins",
    "client_demand": "client demand spending discretionary budget demand environment BFSI North America",
    "risks": "risks challenges headwinds macro uncertainty attrition competition",
    "opportunities": "opportunities growth drivers market expansion new services",
    "industry_outlook": "industry outlook IT services market trends sector demand",
}


class QualitativeAnalysisInput(BaseModel):
    """Input schema for QualitativeAnalysisTool."""

    company: str = Field(default="TCS", description="Company name to analyze")
    focus_areas: list[str] = Field(
        default_factory=list,
        description=(
            "Optional list of focus areas from: management_sentiment, forward_guidance, "
            "strategic_themes, ai_strategy, margins, deal_pipeline, client_demand, "
            "risks, opportunities, industry_outlook"
        ),
    )


def _summarize_chunks(chunks: list[Document], max_chars: int = 600) -> list[str]:
    """Create concise, quarter-attributed citations from retrieved chunks."""
    summaries: list[str] = []
    for doc in chunks:
        filename = doc.metadata.get("filename", "unknown")
        quarter = doc.metadata.get("fiscal_quarter", "Unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        content = doc.page_content.strip().replace("\n", " ")
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        summaries.append(f"[{quarter} | {filename} #chunk-{chunk_idx}] {content}")
    return summaries


def _derive_sentiment(evidence: list[str]) -> str:
    """Keyword-based sentiment heuristic from retrieved evidence."""
    text = " ".join(evidence).lower()
    positive = sum(
        text.count(w)
        for w in ("strong", "robust", "confident", "growth", "momentum", "resilient", "healthy")
    )
    negative = sum(
        text.count(w)
        for w in ("weak", "cautious", "headwind", "decline", "pressure", "uncertain", "slowdown")
    )
    if positive > negative * 1.5:
        return "Positive"
    if negative > positive * 1.5:
        return "Cautious/Negative"
    return "Neutral/Mixed"


def run_qualitative_analysis(
    settings: Settings,
    company: str = "TCS",
    focus_areas: list[str] | None = None,
) -> dict[str, Any]:
    """
    Execute full RAG pipeline across earnings transcripts and return structured analysis.

    Raises:
        FileNotFoundError: If transcript documents are missing.
        RuntimeError: On embedding or retrieval failures.
    """
    vector_store = get_or_build_vector_store(settings)

    areas = focus_areas or list(ANALYSIS_QUERIES.keys())
    analysis: dict[str, Any] = {
        "company": company,
        "analysis_dimensions": {},
        "quarters_covered": [],
        "source_transcripts": [],
        "supporting_evidence": [],
    }

    all_evidence: list[str] = []
    quarters_seen: set[str] = set()
    files_seen: set[str] = set()
    themes: list[str] = []
    risks: list[str] = []
    opportunities: list[str] = []
    guidance_items: list[str] = []
    ai_mentions: list[str] = []

    for area in areas:
        query_key = area if area in ANALYSIS_QUERIES else "strategic_themes"
        query = f"{company} {ANALYSIS_QUERIES.get(query_key, area)}"
        try:
            chunks = similarity_search(
                vector_store,
                query,
                top_k=settings.rag_top_k,
            )
        except Exception as exc:
            logger.error("Similarity search failed for %s: %s", area, exc)
            analysis["analysis_dimensions"][area] = {"error": str(exc)}
            continue

        for doc in chunks:
            q = doc.metadata.get("fiscal_quarter")
            fn = doc.metadata.get("filename")
            if q and q != "Unknown":
                quarters_seen.add(q)
            if fn:
                files_seen.add(fn)

        evidence = _summarize_chunks(chunks)
        all_evidence.extend(evidence)
        analysis["analysis_dimensions"][area] = {
            "query": query,
            "evidence_count": len(evidence),
            "evidence": evidence[:5],
        }

        if area in ("strategic_themes", "ai_strategy"):
            themes.extend(evidence[:3])
        if area == "risks":
            risks.extend(evidence[:3])
        if area == "opportunities":
            opportunities.extend(evidence[:3])
        if area == "forward_guidance":
            guidance_items.extend(evidence[:3])
        if area == "ai_strategy":
            ai_mentions.extend(evidence[:3])

    sentiment = _derive_sentiment(all_evidence)

    analysis.update(
        {
            "quarters_covered": sorted(quarters_seen),
            "source_transcripts": sorted(files_seen),
            "management_sentiment": sentiment,
            "forward_guidance": guidance_items[:5] or ["No explicit guidance retrieved"],
            "themes": list(dict.fromkeys(themes))[:8],
            "ai_strategy": list(dict.fromkeys(ai_mentions))[:5],
            "margins_outlook": analysis["analysis_dimensions"]
            .get("margins", {})
            .get("evidence", ["Margin commentary not found in transcripts"])[:3],
            "deal_pipeline": analysis["analysis_dimensions"]
            .get("deal_pipeline", {})
            .get("evidence", ["Deal pipeline details not found"])[:3],
            "client_demand": analysis["analysis_dimensions"]
            .get("client_demand", {})
            .get("evidence", ["Client demand signals not found"])[:3],
            "key_risks": list(dict.fromkeys(risks))[:6],
            "key_opportunities": list(dict.fromkeys(opportunities))[:6],
            "industry_outlook": analysis["analysis_dimensions"]
            .get("industry_outlook", {})
            .get("evidence", ["Industry outlook not found"])[:3],
            "supporting_evidence": list(dict.fromkeys(all_evidence))[:15],
        }
    )

    return analysis


def create_qualitative_analysis_tool(settings: Settings) -> StructuredTool:
    """Create the QualitativeAnalysisTool LangChain StructuredTool."""

    def _run(company: str = "TCS", focus_areas: list[str] | None = None) -> str:
        data = run_qualitative_analysis(
            settings,
            company=company,
            focus_areas=focus_areas or None,
        )
        return json.dumps(data, indent=2, default=str)

    return StructuredTool.from_function(
        func=_run,
        name="QualitativeAnalysisTool",
        description=(
            "Run semantic RAG search across historical TCS earnings call transcripts "
            "(2-3+ quarters) stored in FAISS. Extracts management sentiment, forward "
            "guidance, recurring themes, AI strategy, margin commentary, deal pipeline, "
            "client demand, risks, and opportunities with quarter & filename citations."
        ),
        args_schema=QualitativeAnalysisInput,
    )
