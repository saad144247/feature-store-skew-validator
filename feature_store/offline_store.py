import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.schemas import EntityFeatureRecord

try:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    _HAS_ARROW_PANDAS = True
    FEATURE_ARROW_SCHEMA = pa.schema(
        [
            pa.field("entity_id", pa.string(), nullable=False),
            pa.field("event_timestamp", pa.int64(), nullable=False),
            pa.field("amount_imputed", pa.float64(), nullable=False),
            pa.field("merchant_category_imputed", pa.string(), nullable=False),
            pa.field("channel_imputed", pa.string(), nullable=False),
            pa.field("rolling_amount_mean_3", pa.float64(), nullable=False),
            pa.field("rolling_amount_sum_3", pa.float64(), nullable=False),
            pa.field("rolling_amount_mean_3600s", pa.float64(), nullable=False),
            pa.field("merchant_category_hash", pa.int64(), nullable=False),
            pa.field("channel_hash", pa.int64(), nullable=False),
            pa.field("category_channel_cross_hash", pa.int64(), nullable=False),
        ]
    )
except ImportError:
    pd = None
    pa = None
    pq = None
    _HAS_ARROW_PANDAS = False
    FEATURE_ARROW_SCHEMA = None


class OfflineParquetStore:
    """Offline analytical feature store backed by Parquet (with JSON fallback if Arrow/Pandas unavailable)."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        parquet_path: Optional[Path] = None,
    ) -> None:
        self.config = config or get_config()
        self.parquet_path = Path(parquet_path or self.config.parquet_path)
        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path = self.parquet_path.with_suffix(".json")

    def _read_rows_fallback(self, entity_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not self.json_path.exists():
            return []
        raw_text = self.json_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []
        rows: List[Dict[str, Any]] = json.loads(raw_text)
        if entity_ids:
            allowed = set(entity_ids)
            rows = [r for r in rows if r.get("entity_id") in allowed]
        return rows

    def write_records(self, records: Sequence[EntityFeatureRecord], mode: str = "overwrite") -> Path:
        """Persist feature records to Parquet or JSON fallback. Supports 'overwrite' or 'append'."""
        rows = [r.to_feature_dict() for r in records]

        if not _HAS_ARROW_PANDAS:
            if mode == "append":
                existing_rows = self._read_rows_fallback()
                combined = existing_rows + rows
                deduped: Dict[tuple, Dict[str, Any]] = {}
                for item in combined:
                    key = (item.get("entity_id"), item.get("event_timestamp"))
                    deduped[key] = item
                final_rows = list(deduped.values())
            else:
                deduped = {}
                for item in rows:
                    key = (item.get("entity_id"), item.get("event_timestamp"))
                    deduped[key] = item
                final_rows = list(deduped.values())

            final_rows.sort(key=lambda r: (str(r.get("entity_id", "")), int(r.get("event_timestamp", 0))))
            self.json_path.write_text(json.dumps(final_rows, indent=2), encoding="utf-8")
            return self.json_path

        if not rows:
            df = pd.DataFrame(columns=[f.name for f in FEATURE_ARROW_SCHEMA])
        else:
            df = pd.DataFrame(rows)

        if mode == "append" and self.parquet_path.exists():
            existing_df = self.read_dataframe()
            df = pd.concat([existing_df, df], ignore_index=True)
            df = df.drop_duplicates(subset=["entity_id", "event_timestamp"], keep="last")

        if not df.empty:
            df = df.sort_values(["entity_id", "event_timestamp"]).reset_index(drop=True)

        table = pa.Table.from_pandas(df, schema=FEATURE_ARROW_SCHEMA, preserve_index=False)
        pq.write_table(table, self.parquet_path, compression="snappy")
        return self.parquet_path

    def read_dataframe(self, entity_ids: Optional[List[str]] = None) -> Any:
        if not _HAS_ARROW_PANDAS:
            return self._read_rows_fallback(entity_ids=entity_ids)

        if not self.parquet_path.exists():
            return pd.DataFrame(columns=[f.name for f in FEATURE_ARROW_SCHEMA])

        filters = None
        if entity_ids:
            filters = [("entity_id", "in", entity_ids)]

        table = pq.read_table(self.parquet_path, schema=FEATURE_ARROW_SCHEMA, filters=filters)
        return table.to_pandas()

    def read_records(self, entity_ids: Optional[List[str]] = None) -> List[EntityFeatureRecord]:
        if not _HAS_ARROW_PANDAS:
            rows = self._read_rows_fallback(entity_ids=entity_ids)
            return [EntityFeatureRecord(**row) for row in rows]

        df = self.read_dataframe(entity_ids=entity_ids)
        records: List[EntityFeatureRecord] = []
        for row in df.to_dict(orient="records"):
            records.append(EntityFeatureRecord(**row))
        return records