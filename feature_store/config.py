from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FeatureStoreConfig(BaseSettings):
    """Configuration for offline Parquet store, online SQLite/PostgreSQL store, and skew checks."""

    model_config = SettingsConfigDict(
        env_prefix="FEATURE_STORE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "staging", "production", "test"] = "development"
    data_dir: Path = Path("./data")
    parquet_path: Path = Path("./data/offline_features.parquet")
    online_backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: Path = Path("./data/online_features.db")
    postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/feature_store"

    hash_buckets: int = Field(default=1024, gt=0)
    hash_seed: int = Field(default=42, ge=0)

    skew_atol: float = Field(default=1e-6, ge=0.0)
    skew_rtol: float = Field(default=1e-5, ge=0.0)

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        if self.online_backend == "sqlite":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_config() -> FeatureStoreConfig:
    return FeatureStoreConfig()