"""LangChain tool wrapper for dynamic document discovery & download."""

from __future__ import annotations

import json

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.config import Settings
from app.documents.collector import collect_documents, transcript_inventory


class DocumentCollectorInput(BaseModel):
    """Input schema for DocumentCollectorTool."""

    max_transcripts: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum number of recent quarterly transcripts to ensure are downloaded",
    )


def create_document_collector_tool(settings: Settings) -> StructuredTool:
    """Create a LangChain tool that discovers & downloads latest TCS filings from Screener.in."""

    def _run(max_transcripts: int = 3) -> str:
        report = collect_documents(settings, max_transcripts=max_transcripts)
        inventory = transcript_inventory(settings)
        return json.dumps(
            {
                "collection_report": report.to_dict(),
                "transcript_inventory": inventory,
            },
            indent=2,
            default=str,
        )

    return StructuredTool.from_function(
        func=_run,
        name="DocumentCollectorTool",
        description=(
            "Discover and download the latest TCS quarterly earnings call transcripts "
            "and quarterly financial results table from Screener.in / BSE filings, "
            "with SHA-256 verification and deduplication."
        ),
        args_schema=DocumentCollectorInput,
    )
