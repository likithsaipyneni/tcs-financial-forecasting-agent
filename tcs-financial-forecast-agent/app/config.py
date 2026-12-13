"""Application configuration loaded from environment variables / `.env`."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration for the forecast agent service."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ------------------------------------------------------------------ LLM
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-flash-latest", alias="GEMINI_MODEL")
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE")
    llm_timeout_seconds: int = Field(default=120, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")
    agent_max_iterations: int = Field(default=6, alias="AGENT_MAX_ITERATIONS")

    # ---------------------------------------------------------------- MySQL
    mysql_host: str = Field(default="localhost", alias="MYSQL_HOST")
    mysql_port: int = Field(default=3306, alias="MYSQL_PORT")
    mysql_user: str = Field(default="root", alias="MYSQL_USER")
    mysql_password: str = Field(default="", alias="MYSQL_PASSWORD")
    mysql_database: str = Field(default="tcs_forecast", alias="MYSQL_DATABASE")
    mysql_connect_timeout: int = Field(default=5, alias="MYSQL_CONNECT_TIMEOUT")
    # Optional full SQLAlchemy URL override (used by tests / alternative DBs).
    database_url_override: str = Field(default="", alias="DATABASE_URL")
    db_init_on_startup: bool = Field(default=True, alias="DB_INIT_ON_STARTUP")

    # ------------------------------------------------------ Document sources
    screener_company_url: str = Field(
        default="https://www.screener.in/company/TCS/consolidated/",
        alias="SCREENER_COMPANY_URL",
    )
    auto_download_documents: bool = Field(default=True, alias="AUTO_DOWNLOAD_DOCUMENTS")
    transcripts_to_download: int = Field(default=3, alias="TRANSCRIPTS_TO_DOWNLOAD")
    http_timeout_seconds: int = Field(default=60, alias="HTTP_TIMEOUT_SECONDS")
    enable_market_data: bool = Field(default=True, alias="ENABLE_MARKET_DATA")

    # ---------------------------------------------------------------- Paths
    project_root: Path = Field(default=PROJECT_ROOT)
    data_dir: Path | None = Field(default=None, alias="DATA_DIR")
    data_reports_dir: Path | None = None
    data_transcripts_dir: Path | None = None
    data_excel_dir: Path | None = None
    vectorstore_dir: Path | None = None
    logs_dir: Path | None = None
    prompts_dir: Path | None = None

    # ------------------------------------------------------------------ RAG
    embedding_provider: str = Field(default="huggingface", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )
    gemini_embedding_model: str = Field(
        default="models/gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL"
    )
    chunk_size: int = 1000
    chunk_overlap: int = 200
    rag_top_k: int = 6

    def model_post_init(self, __context: object) -> None:
        """Resolve derived paths after settings load."""
        root = self.project_root
        data = self.data_dir or root / "data"
        self.data_dir = data
        if self.data_reports_dir is None:
            self.data_reports_dir = data / "reports"
        if self.data_transcripts_dir is None:
            self.data_transcripts_dir = data / "transcripts"
        if self.data_excel_dir is None:
            self.data_excel_dir = data / "excel"
        if self.vectorstore_dir is None:
            self.vectorstore_dir = root / "vectorstore"
        if self.logs_dir is None:
            self.logs_dir = root / "logs"
        if self.prompts_dir is None:
            self.prompts_dir = root / "app" / "prompts"

    @property
    def documents_manifest_path(self) -> Path:
        """JSON manifest of every collected document (source URL, SHA-256, period)."""
        return self.data_dir / "documents_manifest.json"

    @property
    def quarterly_results_path(self) -> Path:
        """Cached quarterly results table scraped from the documents source."""
        return self.data_excel_dir / "screener_quarterly_results.json"

    @property
    def server_url(self) -> str:
        """MySQL server URL without a database (used to auto-create the schema)."""
        return (
            f"mysql+pymysql://{quote_plus(self.mysql_user)}:{quote_plus(self.mysql_password)}"
            f"@{self.mysql_host}:{self.mysql_port}/?charset=utf8mb4"
        )

    @property
    def database_url(self) -> str:
        """SQLAlchemy connection URL."""
        if self.database_url_override:
            return self.database_url_override
        return (
            f"mysql+pymysql://{quote_plus(self.mysql_user)}:{quote_plus(self.mysql_password)}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}?charset=utf8mb4"
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
