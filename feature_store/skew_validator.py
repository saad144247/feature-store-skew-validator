from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.offline_store import OfflineParquetStore
from feature_store.online_store import OnlineFeatureStore
from feature_store.schemas import SkewColumnReport, SkewValidationReport

FLOAT_FEATURE_COLS = [
    "amount_imputed",
    "rolling_amount_mean_3",
    "rolling_amount_sum_3",
    "rolling_amount_mean_3600s",
]

INT_FEATURE_COLS = [
    "merchant_category_hash",
    "channel_hash",
    "category_channel_cross_hash",
]

STR_FEATURE_COLS = [
    "merchant_category_imputed",
    "channel_imputed",
]


class SkewParityValidator:
    """Validates numerical and categorical parity between offline Parquet and online store."""

    def __init__(
        self,
        offline_store: OfflineParquetStore,
        online_store: OnlineFeatureStore,
        config: Optional[FeatureStoreConfig] = None,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
    ) -> None:
        self.offline_store = offline_store
        self.online_store = online_store
        self.config = config or get_config()
        self.atol = float(self.config.skew_atol if atol is None else atol)
        self.rtol = float(self.config.skew_rtol if rtol is None else rtol)

    def validate(self, max_sample_mismatches: int = 5) -> SkewValidationReport:
        offline_df = self.offline_store.read_dataframe()
        online_rows = self.online_store.fetch_all_for_comparison()
        online_df = pd.DataFrame(online_rows)

        if offline_df.empty and online_df.empty:
            return SkewValidationReport(
                passed=True,
                total_entities_checked=0,
                atol=self.atol,
                rtol=self.rtol,
                columns=[],
            )

        if offline_df.empty or online_df.empty:
            return SkewValidationReport(
                passed=False,
                total_entities_checked=max(len(offline_df), len(online_df)),
                atol=self.atol,
                rtol=self.rtol,
                columns=[
                    SkewColumnReport(
                        column="__dataset_presence__",
                        dtype="presence",
                        compared_rows=max(len(offline_df), len(online_df)),
                        mismatched_rows=max(len(offline_df), len(online_df)),
                        max_abs_diff=float("inf"),
                        max_rel_diff=float("inf"),
                        passed=False,
                        sample_mismatches=[
                            {
                                "offline_count": len(offline_df),
                                "online_count": len(online_df),
                            }
                        ],
                    )
                ],
            )

        merged = pd.merge(
            offline_df,
            online_df,
            on=["entity_id", "event_timestamp"],
            suffixes=("_offline", "_online"),
            how="outer",
        )

        column_reports: List[SkewColumnReport] = []
        overall_passed = True

        for col in FLOAT_FEATURE_COLS:
            off_s = merged[f"{col}_offline"]
            on_s = merged[f"{col}_online"]
            report = self._compare_float_series(
                col_name=col,
                keys_df=merged[["entity_id", "event_timestamp"]],
                off_series=off_s,
                on_series=on_s,
                max_samples=max_sample_mismatches,
            )
            if not report.passed:
                overall_passed = False
            column_reports.append(report)

        for col in INT_FEATURE_COLS:
            off_s = merged[f"{col}_offline"]
            on_s = merged[f"{col}_online"]
            report = self._compare_int_series(
                col_name=col,
                keys_df=merged[["entity_id", "event_timestamp"]],
                off_series=off_s,
                on_series=on_s,
                max_samples=max_sample_mismatches,
            )
            if not report.passed:
                overall_passed = False
            column_reports.append(report)

        for col in STR_FEATURE_COLS:
            off_s = merged[f"{col}_offline"]
            on_s = merged[f"{col}_online"]
            report = self._compare_str_series(
                col_name=col,
                keys_df=merged[["entity_id", "event_timestamp"]],
                off_series=off_s,
                on_series=on_s,
                max_samples=max_sample_mismatches,
            )
            if not report.passed:
                overall_passed = False
            column_reports.append(report)

        return SkewValidationReport(
            passed=overall_passed,
            total_entities_checked=len(merged),
            atol=self.atol,
            rtol=self.rtol,
            columns=column_reports,
        )

    def _compare_float_series(
        self,
        col_name: str,
        keys_df: pd.DataFrame,
        off_series: pd.Series,
        on_series: pd.Series,
        max_samples: int,
    ) -> SkewColumnReport:
        off_arr = pd.to_numeric(off_series, errors="coerce").to_numpy(dtype=np.float64)
        on_arr = pd.to_numeric(on_series, errors="coerce").to_numpy(dtype=np.float64)

        both_nan = np.isnan(off_arr) & np.isnan(on_arr)
        abs_diff = np.abs(off_arr - on_arr)
        denom = np.maximum(np.abs(on_arr), 1e-12)
        rel_diff = np.where(both_nan, 0.0, abs_diff / denom)

        close_mask = both_nan | np.isclose(off_arr, on_arr, rtol=self.rtol, atol=self.atol, equal_nan=True)
        mismatch_indices = np.where(~close_mask)[0]

        max_abs = float(np.nanmax(abs_diff[~both_nan])) if np.any(~both_nan) else 0.0
        max_rel = float(np.nanmax(rel_diff[~both_nan])) if np.any(~both_nan) else 0.0

        samples: List[Dict[str, Any]] = []
        for idx in mismatch_indices[:max_samples]:
            samples.append(
                {
                    "entity_id": str(keys_df.iloc[idx]["entity_id"]),
                    "event_timestamp": int(keys_df.iloc[idx]["event_timestamp"]),
                    "offline": None if np.isnan(off_arr[idx]) else float(off_arr[idx]),
                    "online": None if np.isnan(on_arr[idx]) else float(on_arr[idx]),
                    "abs_diff": None if np.isnan(abs_diff[idx]) else float(abs_diff[idx]),
                }
            )

        return SkewColumnReport(
            column=col_name,
            dtype="float64",
            compared_rows=len(off_arr),
            mismatched_rows=int(len(mismatch_indices)),
            max_abs_diff=0.0 if np.isnan(max_abs) else max_abs,
            max_rel_diff=0.0 if np.isnan(max_rel) else max_rel,
            passed=len(mismatch_indices) == 0,
            sample_mismatches=samples,
        )

    def _compare_int_series(
        self,
        col_name: str,
        keys_df: pd.DataFrame,
        off_series: pd.Series,
        on_series: pd.Series,
        max_samples: int,
    ) -> SkewColumnReport:
        off_na = off_series.isna().to_numpy()
        on_na = on_series.isna().to_numpy()
        both_na = off_na & on_na

        off_vals = pd.to_numeric(off_series, errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        on_vals = pd.to_numeric(on_series, errors="coerce").fillna(0).to_numpy(dtype=np.int64)

        equal_mask = both_na | ((~off_na) & (~on_na) & (off_vals == on_vals))
        mismatch_indices = np.where(~equal_mask)[0]

        abs_diffs = np.abs(off_vals.astype(np.float64) - on_vals.astype(np.float64))
        max_abs = float(np.max(abs_diffs[~both_na])) if np.any(~both_na) else 0.0

        samples: List[Dict[str, Any]] = []
        for idx in mismatch_indices[:max_samples]:
            samples.append(
                {
                    "entity_id": str(keys_df.iloc[idx]["entity_id"]),
                    "event_timestamp": int(keys_df.iloc[idx]["event_timestamp"]),
                    "offline": None if off_na[idx] else int(off_vals[idx]),
                    "online": None if on_na[idx] else int(on_vals[idx]),
                }
            )

        return SkewColumnReport(
            column=col_name,
            dtype="int64",
            compared_rows=len(off_vals),
            mismatched_rows=int(len(mismatch_indices)),
            max_abs_diff=max_abs,
            max_rel_diff=0.0,
            passed=len(mismatch_indices) == 0,
            sample_mismatches=samples,
        )

    def _compare_str_series(
        self,
        col_name: str,
        keys_df: pd.DataFrame,
        off_series: pd.Series,
        on_series: pd.Series,
        max_samples: int,
    ) -> SkewColumnReport:
        off_na = off_series.isna().to_numpy()
        on_na = on_series.isna().to_numpy()
        both_na = off_na & on_na

        off_strs = off_series.fillna("").astype(str).tolist()
        on_strs = on_series.fillna("").astype(str).tolist()

        mismatches: List[int] = []
        for i in range(len(off_strs)):
            if both_na[i]:
                continue
            if off_na[i] != on_na[i] or off_strs[i] != on_strs[i]:
                mismatches.append(i)

        samples: List[Dict[str, Any]] = []
        for idx in mismatches[:max_samples]:
            samples.append(
                {
                    "entity_id": str(keys_df.iloc[idx]["entity_id"]),
                    "event_timestamp": int(keys_df.iloc[idx]["event_timestamp"]),
                    "offline": None if off_na[idx] else off_strs[idx],
                    "online": None if on_na[idx] else on_strs[idx],
                }
            )

        return SkewColumnReport(
            column=col_name,
            dtype="string",
            compared_rows=len(off_strs),
            mismatched_rows=len(mismatches),
            max_abs_diff=0.0,
            max_rel_diff=0.0,
            passed=len(mismatches) == 0,
            sample_mismatches=samples,
        )