from pathlib import Path
import pytest

from feature_store.config import FeatureStoreConfig
from feature_store.offline_store import OfflineParquetStore
from feature_store.online_store import OnlineFeatureStore
from feature_store.transforms import DeterministicFeatureEngine


@pytest.fixture()
def test_config(tmp_path: Path) -> FeatureStoreConfig:
    data_dir = tmp_path / "data"
    return FeatureStoreConfig(
        env="test",
        data_dir=data_dir,
        parquet_path=data_dir / "features.parquet",
        online_backend="sqlite",
        sqlite_path=data_dir / "features.db",
        hash_buckets=256,
        hash_seed=42,
        skew_atol=1e-9,
        skew_rtol=1e-9,
    )


@pytest.fixture()
def engine(test_config: FeatureStoreConfig) -> DeterministicFeatureEngine:
    return DeterministicFeatureEngine(
        config=test_config,
        numeric_impute_strategy="mean",
        numeric_impute_constant=0.0,
        categorical_impute_strategy="constant",
        categorical_fill_value="MISSING",
        count_window_size=3,
        time_window_seconds=3600,
    )


@pytest.fixture()
def offline_store(test_config: FeatureStoreConfig) -> OfflineParquetStore:
    return OfflineParquetStore(config=test_config)


@pytest.fixture()
def online_store(test_config: FeatureStoreConfig) -> OnlineFeatureStore:
    return OnlineFeatureStore(config=test_config)