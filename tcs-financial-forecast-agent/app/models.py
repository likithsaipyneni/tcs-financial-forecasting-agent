"""SQLAlchemy ORM models."""

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, func
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base

_LONG_TEXT = Text().with_variant(LONGTEXT, "mysql")


class ForecastLog(Base):
    """Persisted forecast request/response audit log in MySQL 8.0."""

    __tablename__ = "forecast_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company: Mapped[str] = mapped_column(String(100), default="TCS", nullable=False)
    request: Mapped[str] = mapped_column(_LONG_TEXT, nullable=False)
    response: Mapped[str] = mapped_column(_LONG_TEXT, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="success", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
