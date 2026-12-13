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
    online_backend: str = "sqlite"
    postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/feature_store"
    hash_buckets: int = 100_003
    hash_seed: int = 42
    skew_atol: float = 1e-6
    skew_rtol: float = 1e-5
    host: str = "0.0.0.0"
    port: int = 8000
    _parquet_path: Optional[Path] = None
    _sqlite_path: Optional[Path] = None

    def __init__(
        self,
        env: str = "dev",
        data_dir: Path = Path("data"),
        online_backend: str = "sqlite",
        postgres_dsn: str = "postgresql://postgres:postgres@localhost:5432/feature_store",
        hash_buckets: int = 100_003,
        hash_seed: int = 42,
        skew_atol: float = 1e-6,
        skew_rtol: float = 1e-5,
        host: str = "0.0.0.0",
        port: int = 8000,
        parquet_path: Optional[Path] = None,
        sqlite_path: Optional[Path] = None,
    ) -> None:
        self.env = env
        self.data_dir = Path(data_dir)
        self.online_backend = online_backend
        self.postgres_dsn = postgres_dsn
        self.hash_buckets = hash_buckets
        self.hash_seed = hash_seed
        self.skew_atol = skew_atol
        self.skew_rtol = skew_rtol
        self.host = host
        self.port = port
        self._parquet_path = Path(parquet_path) if parquet_path is not None else None
        self._sqlite_path = Path(sqlite_path) if sqlite_path is not None else None

    @property
    def parquet_path(self) -> Path:
        return self._parquet_path if self._parquet_path is not None else self.data_dir / "offline_features.parquet"

    @parquet_path.setter
    def parquet_path(self, value: Optional[Path]) -> None:
        self._parquet_path = Path(value) if value is not None else None

    @property
    def sqlite_path(self) -> Path:
        return self._sqlite_path if self._sqlite_path is not None else self.data_dir / "online_features.db"

    @sqlite_path.setter
    def sqlite_path(self, value: Optional[Path]) -> None:
        self._sqlite_path = Path(value) if value is not None else None


def _build_config_from_env() -> FeatureStoreConfig:
    data_dir_env = (
        os.environ.get("FEATURE_STORE_DATA_DIR")
        or os.environ.get("DATA_DIR")
        or "data"
    )
    online_backend_env = (
        os.environ.get("FEATURE_STORE_ONLINE_BACKEND")
        or os.environ.get("ONLINE_BACKEND")
        or "sqlite"
    )
    parquet_env = os.environ.get("FEATURE_STORE_PARQUET_PATH") or os.environ.get("PARQUET_PATH")
    sqlite_env = os.environ.get("FEATURE_STORE_SQLITE_PATH") or os.environ.get("SQLITE_PATH")

    return FeatureStoreConfig(
        env=os.environ.get("FEATURE_STORE_ENV", os.environ.get("ENV", "dev")),
        data_dir=Path(data_dir_env),
        online_backend=online_backend_env,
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
        parquet_path=Path(parquet_env) if parquet_env else None,
        sqlite_path=Path(sqlite_env) if sqlite_env else None,
    )


@lru_cache(maxsize=1)
def _get_cached_config() -> FeatureStoreConfig:
    if _HAS_PYDANTIC_SETTINGS:
        try:
            class _EnvSettings(BaseSettings):  # type: ignore[valid-type,misc]
                model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
                feature_store_env: Optional[str] = None
                feature_store_data_dir: Optional[str] = None
                feature_store_online_backend: Optional[str] = None
                feature_store_postgres_dsn: Optional[str] = None
                feature_store_hash_buckets: Optional[int] = None
                feature_store_hash_seed: Optional[int] = None
                feature_store_skew_atol: Optional[float] = None
                feature_store_skew_rtol: Optional[float] = None
                feature_store_host: Optional[str] = None
                feature_store_port: Optional[int] = None
                feature_store_parquet_path: Optional[str] = None
                feature_store_sqlite_path: Optional[str] = None

            s = _EnvSettings()
            base = _build_config_from_env()
            return FeatureStoreConfig(
                env=s.feature_store_env or base.env,
                data_dir=Path(s.feature_store_data_dir) if s.feature_store_data_dir else base.data_dir,
                online_backend=s.feature_store_online_backend or base.online_backend,
                postgres_dsn=s.feature_store_postgres_dsn or base.postgres_dsn,
                hash_buckets=s.feature_store_hash_buckets if s.feature_store_hash_buckets is not None else base.hash_buckets,
                hash_seed=s.feature_store_hash_seed if s.feature_store_hash_seed is not None else base.hash_seed,
                skew_atol=s.feature_store_skew_atol if s.feature_store_skew_atol is not None else base.skew_atol,
                skew_rtol=s.feature_store_skew_rtol if s.feature_store_skew_rtol is not None else base.skew_rtol,
                host=s.feature_store_host or base.host,
                port=s.feature_store_port if s.feature_store_port is not None else base.port,
                parquet_path=Path(s.feature_store_parquet_path) if s.feature_store_parquet_path else base._parquet_path,
                sqlite_path=Path(s.feature_store_sqlite_path) if s.feature_store_sqlite_path else base._sqlite_path,
            )
        except Exception:
            return _build_config_from_env()
    return _build_config_from_env()


def get_config(env: Optional[str] = None) -> FeatureStoreConfig:
    cfg = _get_cached_config()
    if env:
        cfg.env = env
    return cfg