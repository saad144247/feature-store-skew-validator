from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import pandas as pd  # type: ignore[import-not-found]

    _HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore[assignment]
    _HAS_PANDAS = False


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if _HAS_PANDAS:
        try:
            na_res = pd.isna(val)
            if isinstance(na_res, (bool, np.bool_)):
                return bool(na_res)
        except Exception:
            pass
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, (np.floating, np.number)):
        try:
            return bool(np.isnan(val))
        except Exception:
            return False
    return False


def _to_float_list(values: Sequence[Any]) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for v in values:
        if _is_missing(v):
            out.append(None)
        else:
            out.append(float(v))
    return out


def _to_str_list(values: Sequence[Any]) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    for v in values:
        if _is_missing(v):
            out.append(None)
        else:
            out.append(str(v))
    return out


def _extract_sequence(data: Any) -> List[Any]:
    if _HAS_PANDAS and pd is not None and isinstance(data, pd.Series):
        return data.tolist()
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, (list, tuple)):
        return list(data)
    return list(data)


def _format_like_input(values: List[Any], template: Any) -> Any:
    if _HAS_PANDAS and pd is not None and isinstance(template, pd.Series):
        return pd.Series(values, index=template.index, name=template.name)
    if isinstance(template, np.ndarray):
        return np.array(values)
    return values


def impute_numeric(
    values: Any,
    strategy: str = "mean",
    fill_value: Optional[float] = None,
) -> Any:
    """Impute missing numeric values using mean, median, constant, ffill, or bfill."""
    raw = _extract_sequence(values)
    nums = _to_float_list(raw)
    present = [x for x in nums if x is not None]

    strat = strategy.lower().strip()
    if strat == "constant":
        const_val = 0.0 if fill_value is None else float(fill_value)
        result: List[float] = [const_val if x is None else x for x in nums]
    elif strat == "mean":
        mean_val = float(np.mean(present)) if present else (0.0 if fill_value is None else float(fill_value))
        result = [mean_val if x is None else x for x in nums]
    elif strat == "median":
        med_val = float(np.median(present)) if present else (0.0 if fill_value is None else float(fill_value))
        result = [med_val if x is None else x for x in nums]
    elif strat == "ffill":
        result = []
        last: Optional[float] = float(fill_value) if fill_value is not None else None
        for x in nums:
            if x is not None:
                last = x
                result.append(x)
            else:
                result.append(last if last is not None else 0.0)
    elif strat == "bfill":
        result = [0.0] * len(nums)
        nxt: Optional[float] = float(fill_value) if fill_value is not None else None
        for i in range(len(nums) - 1, -1, -1):
            x = nums[i]
            if x is not None:
                nxt = x
                result[i] = x
            else:
                result[i] = nxt if nxt is not None else 0.0
    else:
        raise ValueError(f"Unsupported numeric imputation strategy: {strategy}")

    return _format_like_input(result, values)


def impute_categorical(
    values: Any,
    strategy: str = "mode",
    fill_value: Optional[str] = None,
) -> Any:
    """Impute missing categorical values using mode or constant."""
    raw = _extract_sequence(values)
    items = _to_str_list(raw)

    strat = strategy.lower().strip()
    if strat == "constant":
        const_val = "MISSING" if fill_value is None else str(fill_value)
        result = [const_val if x is None else x for x in items]
    elif strat == "mode":
        counts: Dict[str, int] = {}
        for x in items:
            if x is not None:
                counts[x] = counts.get(x, 0) + 1
        if counts:
            mode_val = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            mode_val = "MISSING" if fill_value is None else str(fill_value)
        result = [mode_val if x is None else x for x in items]
    else:
        raise ValueError(f"Unsupported categorical imputation strategy: {strategy}")

    return _format_like_input(result, values)


def rolling_count(
    timestamps: Sequence[Union[int, float]],
    window_size: Union[int, float],
    inclusive: bool = True,
) -> List[int]:
    """Count prior/current events within window_size for sorted or arbitrary timestamps."""
    ts = [float(t) for t in timestamps]
    win = float(window_size)
    counts: List[int] = []
    for i, current in enumerate(ts):
        lower = current - win
        c = 0
        for j in range(i + 1):
            t = ts[j]
            if inclusive:
                if lower <= t <= current:
                    c += 1
            else:
                if lower < t <= current:
                    c += 1
        counts.append(c)
    return counts


def rolling_window_agg(
    timestamps: Sequence[Union[int, float]],
    values: Sequence[Union[int, float, None]],
    window_seconds: Union[int, float],
    agg: str = "sum",
) -> List[float]:
    """Compute time-windowed aggregations (sum, mean, count, min, max) over values."""
    ts = [float(t) for t in timestamps]
    vals = _to_float_list(values)
    win = float(window_seconds)
    agg_name = agg.lower().strip()
    out: List[float] = []

    for i, current_t in enumerate(ts):
        lower = current_t - win
        window_vals: List[float] = []
        for j in range(i + 1):
            if lower <= ts[j] <= current_t and vals[j] is not None:
                window_vals.append(vals[j])  # type: ignore[arg-type]

        if not window_vals:
            out.append(0.0)
        elif agg_name == "sum":
            out.append(float(sum(window_vals)))
        elif agg_name == "mean":
            out.append(float(sum(window_vals) / len(window_vals)))
        elif agg_name == "count":
            out.append(float(len(window_vals)))
        elif agg_name == "min":
            out.append(float(min(window_vals)))
        elif agg_name == "max":
            out.append(float(max(window_vals)))
        else:
            raise ValueError(f"Unsupported window aggregation: {agg}")

    return out


def deterministic_hash_bucket(
    key: Union[str, int, float],
    num_buckets: int = 100_003,
    seed: int = 42,
) -> int:
    """Deterministic bucket index using SHA-256 + seed."""
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")
    payload = f"{seed}:{key}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest, 16) % num_buckets


def feature_cross(
    left: Sequence[Any],
    right: Sequence[Any],
    separator: str = "__X__",
    num_buckets: Optional[int] = None,
    seed: int = 42,
) -> List[Union[str, int]]:
    """Create crossed feature values (and optional hashed buckets) for two sequences."""
    left_seq = _extract_sequence(left)
    right_seq = _extract_sequence(right)
    if len(left_seq) != len(right_seq):
        raise ValueError("left and right sequences must have the same length")

    crossed: List[Union[str, int]] = []
    for l_val, r_val in zip(left_seq, right_seq):
        l_str = "NULL" if _is_missing(l_val) else str(l_val)
        r_str = "NULL" if _is_missing(r_val) else str(r_val)
        token = f"{l_str}{separator}{r_str}"
        if num_buckets is not None:
            crossed.append(deterministic_hash_bucket(token, num_buckets=num_buckets, seed=seed))
        else:
            crossed.append(token)
    return crossed


class DeterministicFeatureEngine:
    """Pure-Python deterministic feature transformation engine safe for serverless runtimes."""

    def __init__(self, hash_buckets: int = 100_003, hash_seed: int = 42) -> None:
        self.hash_buckets = hash_buckets
        self.hash_seed = hash_seed
        self._custom_transforms: Dict[str, Callable[..., Any]] = {}

    def register_transform(self, name: str, fn: Callable[..., Any]) -> None:
        self._custom_transforms[name] = fn

    def hash_bucket(self, key: Union[str, int, float], num_buckets: Optional[int] = None) -> int:
        buckets = num_buckets if num_buckets is not None else self.hash_buckets
        return deterministic_hash_bucket(key, num_buckets=buckets, seed=self.hash_seed)

    def cross_features(
        self,
        left: Sequence[Any],
        right: Sequence[Any],
        separator: str = "__X__",
        hashed: bool = False,
        num_buckets: Optional[int] = None,
    ) -> List[Union[str, int]]:
        buckets = (num_buckets or self.hash_buckets) if hashed else None
        return feature_cross(
            left=left,
            right=right,
            separator=separator,
            num_buckets=buckets,
            seed=self.hash_seed,
        )

    def transform_records(
        self,
        records: List[Dict[str, Any]],
        numeric_cols: Optional[Sequence[str]] = None,
        categorical_cols: Optional[Sequence[str]] = None,
        cross_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        """Transform a list of feature dictionaries deterministically."""
        rows = [dict(r) for r in records]
        if not rows:
            return rows

        num_cols = list(numeric_cols or [])
        cat_cols = list(categorical_cols or [])
        pairs = list(cross_pairs or [])

        for col in num_cols:
            col_vals = [r.get(col) for r in rows]
            imputed = impute_numeric(col_vals, strategy="mean")
            for r, val in zip(rows, imputed):
                r[col] = val

        for col in cat_cols:
            col_vals = [r.get(col) for r in rows]
            imputed_cat = impute_categorical(col_vals, strategy="mode")
            for r, val in zip(rows, imputed_cat):
                r[col] = val

        for left_col, right_col in pairs:
            left_vals = [r.get(left_col) for r in rows]
            right_vals = [r.get(right_col) for r in rows]
            crossed_vals = feature_cross(left_vals, right_vals)
            crossed_hashes = feature_cross(
                left_vals, right_vals, num_buckets=self.hash_buckets, seed=self.hash_seed
            )
            key_name = f"{left_col}_x_{right_col}"
            for r, c_val, c_hash in zip(rows, crossed_vals, crossed_hashes):
                r[key_name] = c_val
                r[f"{key_name}_bucket"] = c_hash

        return rows