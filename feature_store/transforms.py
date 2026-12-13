from collections import deque
from typing import List, Optional, Sequence
import numpy as np
import pandas as pd

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.schemas import EntityFeatureRecord, RawEventRecord

try:
    from feature_store._rust_kernels import (
        hash_categories as _rust_hash_categories,
        hash_category_one as _rust_hash_category_one,
        hash_feature_cross as _rust_hash_feature_cross,
        impute_categorical as _rust_impute_categorical,
        impute_numeric as _rust_impute_numeric,
        rolling_agg as _rust_rolling_agg,
        rolling_time_agg as _rust_rolling_time_agg,
    )

    HAS_RUST_KERNELS = True
except ImportError:
    HAS_RUST_KERNELS = False


def _fnv1a_64_seeded(text: str, seed: int) -> int:
    fnv_prime = 0x00000100000001B3
    mask64 = 0xFFFFFFFFFFFFFFFF
    h = (0xCBF29CE484222325 ^ (seed & mask64)) & mask64
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * fnv_prime) & mask64
    h ^= (h >> 33) & mask64
    h = (h * 0xFF51AFD7ED558CCD) & mask64
    h ^= (h >> 33) & mask64
    h = (h * 0xC4CEB9FE1A85EC53) & mask64
    h ^= (h >> 33) & mask64
    return h


def _py_impute_numeric(values: np.ndarray, strategy: str, constant: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).copy()
    isnan = np.isnan(arr)
    if strategy == "constant":
        if not np.isfinite(constant):
            raise ValueError("invalid constant value: non-finite float")
        arr[isnan] = float(constant)
        return arr
    if strategy == "mean":
        valid = arr[~isnan]
        if valid.size == 0:
            raise ValueError("input array is empty and strategy requires non-empty data")
        arr[isnan] = float(np.mean(valid))
        return arr
    if strategy == "median":
        valid = arr[~isnan]
        if valid.size == 0:
            raise ValueError("input array is empty and strategy requires non-empty data")
        arr[isnan] = float(np.median(valid))
        return arr
    if strategy == "forward_fill":
        last_val: Optional[float] = None
        for i in range(arr.size):
            if not np.isnan(arr[i]):
                last_val = float(arr[i])
            else:
                arr[i] = last_val if last_val is not None else float(constant)
        return arr
    if strategy == "backward_fill":
        next_val: Optional[float] = None
        for i in range(arr.size - 1, -1, -1):
            if not np.isnan(arr[i]):
                next_val = float(arr[i])
            else:
                arr[i] = next_val if next_val is not None else float(constant)
        return arr
    raise ValueError(f"unsupported imputation strategy: {strategy}")


def _py_impute_categorical(
    values: Sequence[Optional[str]], strategy: str, fill_value: str
) -> List[str]:
    if strategy == "constant":
        return [
            v if (v is not None and v != "") else fill_value
            for v in values
        ]
    if strategy == "mode":
        counts: dict[str, int] = {}
        for v in values:
            if v is not None and v != "":
                counts[v] = counts.get(v, 0) + 1
        if not counts:
            raise ValueError("input array is empty and strategy requires non-empty data")
        best_val = ""
        best_cnt = 0
        for k in sorted(counts.keys()):
            if counts[k] > best_cnt:
                best_cnt = counts[k]
                best_val = k
        return [
            v if (v is not None and v != "") else best_val
            for v in values
        ]
    raise ValueError(f"unsupported imputation strategy: {strategy}")


def _agg_window_py(vals: Sequence[float], agg: str) -> float:
    finite = [float(x) for x in vals if not np.isnan(x)]
    if not finite:
        return float("nan")
    if agg == "mean":
        return float(sum(finite) / len(finite))
    if agg == "sum":
        return float(sum(finite))
    if agg == "min":
        return float(min(finite))
    if agg == "max":
        return float(max(finite))
    if agg == "count":
        return float(len(finite))
    if agg == "std":
        if len(finite) <= 1:
            return 0.0
        mean_v = sum(finite) / len(finite)
        var_v = sum((x - mean_v) ** 2 for x in finite) / len(finite)
        return float(np.sqrt(var_v))
    raise ValueError(f"unsupported rolling aggregation: {agg}")


def _py_rolling_agg(values: np.ndarray, window: int, agg: str) -> np.ndarray:
    if window <= 0:
        raise ValueError(f"window size must be greater than 0, got {window}")
    _agg_window_py([], agg)
    out = np.zeros(values.shape[0], dtype=np.float64)
    for i in range(values.shape[0]):
        start = max(0, i - window + 1)
        out[i] = _agg_window_py(values[start : i + 1].tolist(), agg)
    return out


def _py_rolling_time_agg(
    timestamps_sec: np.ndarray, values: np.ndarray, window_seconds: int, agg: str
) -> np.ndarray:
    if timestamps_sec.shape[0] != values.shape[0]:
        raise ValueError(
            f"mismatched lengths between timestamps ({timestamps_sec.shape[0]}) "
            f"and values ({values.shape[0]})"
        )
    if window_seconds <= 0:
        raise ValueError(f"time window seconds must be greater than 0, got {window_seconds}")
    _agg_window_py([], agg)
    buf: deque[tuple[int, float]] = deque()
    out = np.zeros(values.shape[0], dtype=np.float64)
    for i in range(values.shape[0]):
        ts = int(timestamps_sec[i])
        val = float(values[i])
        buf.append((ts, val))
        cutoff = ts - window_seconds
        while buf and buf[0][0] < cutoff:
            buf.popleft()
        out[i] = _agg_window_py([v for _, v in buf], agg)
    return out


def _py_hash_category_one(value: Optional[str], num_buckets: int, seed: int) -> int:
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be greater than 0, got {num_buckets}")
    normalized = (
        value.strip().lower()
        if (value is not None and value.strip() != "")
        else "__missing__"
    )
    h = _fnv1a_64_seeded(normalized, seed)
    return int(h % num_buckets)


def _py_hash_categories(
    values: Sequence[Optional[str]], num_buckets: int, seed: int
) -> np.ndarray:
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be greater than 0, got {num_buckets}")
    return np.asarray(
        [_py_hash_category_one(v, num_buckets, seed) for v in values], dtype=np.int64
    )


def _py_hash_feature_cross(
    left_values: Sequence[Optional[str]],
    right_values: Sequence[Optional[str]],
    num_buckets: int,
    seed: int,
) -> np.ndarray:
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be greater than 0, got {num_buckets}")
    max_len = max(len(left_values), len(right_values))
    out = np.zeros(max_len, dtype=np.int64)
    for i in range(max_len):
        lv = left_values[i] if i < len(left_values) else None
        rv = right_values[i] if i < len(right_values) else None
        l_norm = (
            lv.strip().lower() if (lv is not None and lv.strip() != "") else "__missing__"
        )
        r_norm = (
            rv.strip().lower() if (rv is not None and rv.strip() != "") else "__missing__"
        )
        crossed = f"{l_norm}__x__{r_norm}"
        out[i] = int(_fnv1a_64_seeded(crossed, seed) % num_buckets)
    return out


class DeterministicFeatureEngine:
    """Executes identical feature transformations across batch ETL and online inference."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        numeric_impute_strategy: str = "mean",
        numeric_impute_constant: float = 0.0,
        categorical_impute_strategy: str = "constant",
        categorical_fill_value: str = "MISSING",
        count_window_size: int = 3,
        time_window_seconds: int = 3600,
    ) -> None:
        self.config = config or get_config()
        self.numeric_impute_strategy = numeric_impute_strategy
        self.numeric_impute_constant = float(numeric_impute_constant)
        self.categorical_impute_strategy = categorical_impute_strategy
        self.categorical_fill_value = categorical_fill_value
        self.count_window_size = int(count_window_size)
        self.time_window_seconds = int(time_window_seconds)

    def _impute_num(self, values: np.ndarray) -> np.ndarray:
        if HAS_RUST_KERNELS:
            return _rust_impute_numeric(
                values,
                strategy=self.numeric_impute_strategy,
                constant=self.numeric_impute_constant,
            )
        return _py_impute_numeric(
            values,
            strategy=self.numeric_impute_strategy,
            constant=self.numeric_impute_constant,
        )

    def _impute_cat(self, values: List[Optional[str]]) -> List[str]:
        if HAS_RUST_KERNELS:
            return _rust_impute_categorical(
                values,
                strategy=self.categorical_impute_strategy,
                fill_value=self.categorical_fill_value,
            )
        return _py_impute_categorical(
            values,
            strategy=self.categorical_impute_strategy,
            fill_value=self.categorical_fill_value,
        )

    def _roll_agg(self, values: np.ndarray, window: int, agg: str) -> np.ndarray:
        if HAS_RUST_KERNELS:
            return _rust_rolling_agg(values, window, agg)
        return _py_rolling_agg(values, window, agg)

    def _roll_time_agg(
        self, timestamps_sec: np.ndarray, values: np.ndarray, window_seconds: int, agg: str
    ) -> np.ndarray:
        if HAS_RUST_KERNELS:
            return _rust_rolling_time_agg(timestamps_sec, values, window_seconds, agg)
        return _py_rolling_time_agg(timestamps_sec, values, window_seconds, agg)

    def _hash_cats(self, values: List[Optional[str]]) -> np.ndarray:
        if HAS_RUST_KERNELS:
            return _rust_hash_categories(
                values,
                num_buckets=self.config.hash_buckets,
                seed=self.config.hash_seed,
            )
        return _py_hash_categories(
            values,
            num_buckets=self.config.hash_buckets,
            seed=self.config.hash_seed,
        )

    def _hash_cross(
        self, left_values: List[Optional[str]], right_values: List[Optional[str]]
    ) -> np.ndarray:
        if HAS_RUST_KERNELS:
            return _rust_hash_feature_cross(
                left_values,
                right_values,
                num_buckets=self.config.hash_buckets,
                seed=self.config.hash_seed,
            )
        return _py_hash_feature_cross(
            left_values,
            right_values,
            num_buckets=self.config.hash_buckets,
            seed=self.config.hash_seed,
        )

    def transform_records(self, records: Sequence[RawEventRecord]) -> List[EntityFeatureRecord]:
        if not records:
            return []

        entity_ids = [r.entity_id for r in records]
        timestamps = np.asarray([r.event_timestamp for r in records], dtype=np.int64)
        amounts_raw = np.asarray(
            [np.nan if r.amount is None else float(r.amount) for r in records],
            dtype=np.float64,
        )
        categories_raw: List[Optional[str]] = [r.merchant_category for r in records]
        channels_raw: List[Optional[str]] = [r.channel for r in records]

        amount_imputed = self._impute_num(amounts_raw)
        category_imputed = self._impute_cat(categories_raw)
        channel_imputed = self._impute_cat(channels_raw)

        rolling_mean_3 = np.zeros_like(amount_imputed, dtype=np.float64)
        rolling_sum_3 = np.zeros_like(amount_imputed, dtype=np.float64)
        rolling_mean_3600s = np.zeros_like(amount_imputed, dtype=np.float64)

        entity_indices: dict[str, List[int]] = {}
        for idx, eid in enumerate(entity_ids):
            entity_indices.setdefault(eid, []).append(idx)

        for _, idxs in entity_indices.items():
            sub_ts = timestamps[idxs]
            sub_amt = amount_imputed[idxs]

            sub_mean_3 = self._roll_agg(sub_amt, self.count_window_size, "mean")
            sub_sum_3 = self._roll_agg(sub_amt, self.count_window_size, "sum")
            sub_mean_time = self._roll_time_agg(
                sub_ts, sub_amt, self.time_window_seconds, "mean"
            )

            for pos, orig_idx in enumerate(idxs):
                rolling_mean_3[orig_idx] = float(sub_mean_3[pos])
                rolling_sum_3[orig_idx] = float(sub_sum_3[pos])
                rolling_mean_3600s[orig_idx] = float(sub_mean_time[pos])

        cat_hashes = self._hash_cats([x for x in category_imputed])
        chan_hashes = self._hash_cats([x for x in channel_imputed])
        cross_hashes = self._hash_cross(
            [x for x in category_imputed], [x for x in channel_imputed]
        )

        results: List[EntityFeatureRecord] = []
        for i in range(len(records)):
            results.append(
                EntityFeatureRecord(
                    entity_id=entity_ids[i],
                    event_timestamp=int(timestamps[i]),
                    amount_imputed=float(amount_imputed[i]),
                    merchant_category_imputed=str(category_imputed[i]),
                    channel_imputed=str(channel_imputed[i]),
                    rolling_amount_mean_3=float(rolling_mean_3[i]),
                    rolling_amount_sum_3=float(rolling_sum_3[i]),
                    rolling_amount_mean_3600s=float(rolling_mean_3600s[i]),
                    merchant_category_hash=int(cat_hashes[i]),
                    channel_hash=int(chan_hashes[i]),
                    category_channel_cross_hash=int(cross_hashes[i]),
                )
            )
        return results

    def transform_single_with_history(
        self,
        current_event: RawEventRecord,
        history_events: Optional[Sequence[RawEventRecord]] = None,
    ) -> EntityFeatureRecord:
        ordered_history = sorted(
            list(history_events or []),
            key=lambda r: r.event_timestamp,
        )
        combined = [*ordered_history, current_event]
        transformed = self.transform_records(combined)
        return transformed[-1]

    def hash_single_category(self, value: Optional[str]) -> int:
        if HAS_RUST_KERNELS:
            return int(
                _rust_hash_category_one(
                    value,
                    num_buckets=self.config.hash_buckets,
                    seed=self.config.hash_seed,
                )
            )
        return _py_hash_category_one(
            value,
            num_buckets=self.config.hash_buckets,
            seed=self.config.hash_seed,
        )

    @staticmethod
    def records_to_dataframe(records: Sequence[EntityFeatureRecord]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(
                columns=[
                    "entity_id",
                    "event_timestamp",
                    "amount_imputed",
                    "merchant_category_imputed",
                    "channel_imputed",
                    "rolling_amount_mean_3",
                    "rolling_amount_sum_3",
                    "rolling_amount_mean_3600s",
                    "merchant_category_hash",
                    "channel_hash",
                    "category_channel_cross_hash",
                ]
            )
        return pd.DataFrame([r.to_feature_dict() for r in records])