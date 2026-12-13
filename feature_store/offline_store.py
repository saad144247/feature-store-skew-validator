from pathlib import Path
from typing import List, Optional, Sequence
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.schemas import EntityFeatureRecord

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


class OfflineParquetStore:
    """Offline analytical feature store backed by Apache Parquet."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        parquet_path: Optional[Path] = None,
    ) -> None:
        self.config = config or get_config()
        self.parquet_path = Path(parquet_path or self.config.parquet_path)
        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)

    def write_records(self, records: Sequence[EntityFeatureRecord], mode: str = "overwrite") -> Path:
        """Persist feature records to Parquet. Supports 'overwrite' or 'append' (deduped by key)."""
        rows = [r.to_feature_dict() for r in records]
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

    def read_dataframe(self, entity_ids: Optional[List[str]] = None) -> pd.DataFrame:
        if not self.parquet_path.exists():
            return pd.DataFrame(columns=[f.name for f in FEATURE_ARROW_SCHEMA])

        filters = None
        if entity_ids:
            filters = [("entity_id", "in", entity_ids)]

        table = pq.read_table(self.parquet_path, schema=FEATURE_ARROW_SCHEMA, filters=filters)
        return table.to_pandas()

    def read_records(self, entity_ids: Optional[List[str]] = None) -> List[EntityFeatureRecord]:
        df = self.read_dataframe(entity_ids=entity_ids)
        records: List[EntityFeatureRecord] = []
        for row in df.to_dict(orient="records"):
            records.append(EntityFeatureRecord(**row))
        return records