import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    _HAS_PYDANTIC_SETTINGS = True
except ImportError:
    BaseSettings = object  # type: ignore[misc,assignment]
    SettingsConfigDict = dict  # type: ignore[misc,assignment]
    _HAS_PYDANTIC_SETTINGS = False


@dataclass
class FeatureStoreConfig:
    env: str = "dev"
    data_dir: Path = Path("data")
    postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/feature_store"
    hash_buckets: int = 100_003
    hash_seed: int = 42
    skew_atol: float = 1e-6
    skew_rtol: float = 1e-5
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def parquet_path(self) -> Path:
        return Path(self.data_dir) / "offline_features.parquet"

    @property
    def sqlite_path(self) -> Path:
        return Path(self.data_dir) / "online_features.db"


def _build_config_from_env() -> FeatureStoreConfig:
    data_dir_env = (
        os.environ.get("FEATURE_STORE_DATA_DIR")
        or os.environ.get("DATA_DIR")
        or "data"
    )
    return FeatureStoreConfig(
        env=os.environ.get("FEATURE_STORE_ENV", os.environ.get("ENV", "dev")),
        data_dir=Path(data_dir_env),
        postgres_dsn=os.environ.get(
            "FEATURE_STORE_POSTGRES_DSN",
            os.environ.get("POSTGRES_DSN", "postgresql://postgres:postgres@localhost:5432/feature_store"),
        ),
        hash_buckets=int(os.environ.get("FEATURE_STORE_HASH_BUCKETS", os.environ.get("HASH_BUCKETS", "100003"))),
        hash_seed=int(os.environ.get("FEATURE_STORE_HASH_SEED", os.environ.get("HASH_SEED", "42"))),
        skew_atol=float(os.environ.get("FEATURE_STORE_SKEW_ATOL", os.environ.get("SKEW_ATOL", "1e-6"))),
        skew_rtol=float(os.environ.get("FEATURE_STORE_SKEW_RTOL", os.environ.get("SKEW_RTOL", "1e-5"))),
        host=os.environ.get("FEATURE_STORE_HOST", os.environ.get("HOST", "0.0.0.0")),
        port=int(os.environ.get("FEATURE_STORE_PORT", os.environ.get("PORT", "8000"))),
    )


@lru_cache(maxsize=1)
def get_config() -> FeatureStoreConfig:
    if _HAS_PYDANTIC_SETTINGS:
        try:
            class _EnvSettings(BaseSettings):  # type: ignore[valid-type,misc]
                model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
                feature_store_env: Optional[str] = None
                feature_store_data_dir: Optional[str] = None
                feature_store_postgres_dsn: Optional[str] = None
                feature_store_hash_buckets: Optional[int] = None
                feature_store_hash_seed: Optional[int] = None
                feature_store_skew_atol: Optional[float] = None
                feature_store_skew_rtol: Optional[float] = None
                feature_store_host: Optional[str] = None
                feature_store_port: Optional[int] = None

            s = _EnvSettings()
            base = _build_config_from_env()
            return FeatureStoreConfig(
                env=s.feature_store_env or base.env,
                data_dir=Path(s.feature_store_data_dir) if s.feature_store_data_dir else base.data_dir,
                postgres_dsn=s.feature_store_postgres_dsn or base.postgres_dsn,
                hash_buckets=s.feature_store_hash_buckets if s.feature_store_hash_buckets is not None else base.hash_buckets,
                hash_seed=s.feature_store_hash_seed if s.feature_store_hash_seed is not None else base.hash_seed,
                skew_atol=s.feature_store_skew_atol if s.feature_store_skew_atol is not None else base.skew_atol,
                skew_rtol=s.feature_store_skew_rtol if s.feature_store_skew_rtol is not None else base.skew_rtol,
                host=s.feature_store_host or base.host,
                port=s.feature_store_port if s.feature_store_port is not None else base.port,
            )
        except Exception:
            return _build_config_from_env()
    return _build_config_from_env()