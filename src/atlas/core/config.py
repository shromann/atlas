"""Configuration for the Atlas research platform.

Settings are loaded from environment variables and an optional ``.env`` file.
Provider credentials should never be committed; they live in environment
variables or a secrets manager.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AtlasSettings(BaseSettings):
    """Global Atlas configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ATLAS_",
        extra="ignore",
    )

    # ---- Research environment ----
    environment: str = Field(default="development", description="dev | staging | production")
    data_dir: Path = Field(default=Path("./data"), description="Directory for persisted research data")
    log_level: str = Field(default="INFO", description="Structured logging level")

    # ---- LSE Data provider (financial) ----
    lse_api_key: str | None = Field(
        default=None,
        description="LSE Data 3.0 API key (also read as LSE_API_KEY)",
    )
    lse_data_url: str = Field(
        default="https://download.londonstrategicedge.com",
        description="LSE Data 3.0 base URL",
    )
    lse_ws_url: str = Field(
        default="wss://data-ws.londonstrategicedge.com",
        description="LSE Data 3.0 WebSocket URL",
    )

    # ---- NewsData.io provider (news) ----
    newsdata_api_key: str | None = Field(
        default=None,
        description="NewsData.io API key",
    )
    newsdata_base_url: str = Field(
        default="https://newsdata.io/api/1/news",
        description="NewsData.io news endpoint",
    )

    # ---- twscrape provider (social) ----
    twscrape_db_path: Path = Field(
        default=Path("./data/twscrape_accounts.db"),
        description="twscrape account database path",
    )

    # ---- Experiment / research defaults ----
    default_horizons: list[str] = Field(
        default_factory=lambda: ["5min", "15min", "1h", "4h", "1d", "5d", "20d"],
        description="Default prediction horizons",
    )
    random_seed: int = Field(default=42, description="Default random seed for reproducibility")


def load_settings() -> AtlasSettings:
    """Load Atlas settings from environment / .env."""
    return AtlasSettings()

