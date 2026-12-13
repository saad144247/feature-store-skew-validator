import math
import numpy as np
import pytest

from feature_store.config import FeatureStoreConfig
from feature_store.transforms import DeterministicFeatureEngine


def _make_engine(
    num_impute: str = "mean",
    num_const: float = 0.0,
    cat_impute: str = "constant",
    cat_fill: str = "MISSING",
    buckets: int = 1024,
    seed: int = 42,
) -> DeterministicFeatureEngine:
    cfg = FeatureStoreConfig(
        env="test",
        hash_buckets=buckets,
        hash_seed=seed,
    )
    return DeterministicFeatureEngine(
        config=cfg,
        numeric_impute_strategy=num_impute,
        numeric_impute_constant=num_const,
        categorical_impute_strategy=cat_impute,
        categorical_fill_value=cat_fill,
        count_window_size=2,
        time_window_seconds=1000,
    )


def test_impute_numeric_mean_and_constant() -> None:
    arr = np.array([10.0, np.nan, 30.0, np.nan], dtype=np.float64)

    eng_mean = _make_engine(num_impute="mean")
    mean_imputed = eng_mean._impute_num(arr)
    assert np.allclose(mean_imputed, np.array([10.0, 20.0, 30.0, 20.0]))

    eng_const = _make_engine(num_impute="constant", num_const=-1.0)
    const_imputed = eng_const._impute_num(arr)
    assert np.allclose(const_imputed, np.array([10.0, -1.0, 30.0, -1.0]))


def test_impute_numeric_median_ffill_bfill() -> None:
    arr = np.array([np.nan, 5.0, np.nan, 15.0, np.nan], dtype=np.float64)

    eng_med = _make_engine(num_impute="median")
    med = eng_med._impute_num(arr)
    assert np.allclose(med, np.array([10.0, 5.0, 10.0, 15.0, 10.0]))

    eng_ffill = _make_engine(num_impute="forward_fill", num_const=99.0)
    ffill = eng_ffill._impute_num(arr)
    assert np.allclose(ffill, np.array([99.0, 5.0, 5.0, 15.0, 15.0]))

    eng_bfill = _make_engine(num_impute="backward_fill", num_const=-99.0)
    bfill = eng_bfill._impute_num(arr)
    assert np.allclose(bfill, np.array([5.0, 5.0, 15.0, 15.0, -99.0]))


def test_impute_numeric_invalid_strategy() -> None:
    arr = np.array([1.0, 2.0], dtype=np.float64)
    eng = _make_engine(num_impute="unknown_mode")
    with pytest.raises(ValueError):
        eng._impute_num(arr)


def test_impute_categorical_constant_and_mode() -> None:
    vals = ["electronics", None, "", "electronics", "books", None]

    eng_const = _make_engine(cat_impute="constant", cat_fill="MISSING")
    const_out = eng_const._impute_cat(vals)
    assert const_out == ["electronics", "MISSING", "MISSING", "electronics", "books", "MISSING"]

    eng_mode = _make_engine(cat_impute="mode", cat_fill="MISSING")
    mode_out = eng_mode._impute_cat(vals)
    assert mode_out == ["electronics", "electronics", "electronics", "electronics", "books", "electronics"]


def test_rolling_count_and_time_windows() -> None:
    eng = _make_engine()
    vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)

    r_mean = eng._roll_agg(vals, 2, "mean")
    assert np.allclose(r_mean, np.array([10.0, 15.0, 25.0, 35.0]))

    r_sum = eng._roll_agg(vals, 3, "sum")
    assert np.allclose(r_sum, np.array([10.0, 30.0, 60.0, 90.0]))

    ts = np.array([1000, 1100, 2500, 5000], dtype=np.int64)
    t_mean = eng._roll_time_agg(ts, vals, 1000, "mean")
    assert np.allclose(t_mean, np.array([10.0, 15.0, 30.0, 40.0]))
    assert not math.isnan(float(t_mean[-1]))


def test_deterministic_hashing_and_feature_cross() -> None:
    eng1 = _make_engine(buckets=128, seed=7)
    eng2 = _make_engine(buckets=128, seed=7)
    b1 = eng1.hash_single_category("  Electronics ")
    b2 = eng2.hash_single_category("electronics")
    assert b1 == b2
    assert 0 <= b1 < 128

    eng_main = _make_engine(buckets=512, seed=42)
    vec = eng_main._hash_cats(["A", "B", None])
    assert len(vec) == 3
    assert all(0 <= int(x) < 64 for x in _make_engine(buckets=64, seed=42)._hash_cats(["A", "B", None]))

    crossed = eng_main._hash_cross(["retail", "travel"], ["web", "ios"])
    assert len(crossed) == 2
    assert all(0 <= int(x) < 512 for x in crossed)