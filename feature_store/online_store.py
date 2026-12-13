import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.schemas import EntityFeatureRecord

SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS online_features (
    entity_id TEXT NOT NULL,
    event_timestamp INTEGER NOT NULL,
    amount_imputed REAL NOT NULL,
    merchant_category_imputed TEXT NOT NULL,
    channel_imputed TEXT NOT NULL,
    rolling_amount_mean_3 REAL NOT NULL,
    rolling_amount_sum_3 REAL NOT NULL,
    rolling_amount_mean_3600s REAL NOT NULL,
    merchant_category_hash INTEGER NOT NULL,
    channel_hash INTEGER NOT NULL,
    category_channel_cross_hash INTEGER NOT NULL,
    PRIMARY KEY (entity_id, event_timestamp)
);
CREATE INDEX IF NOT EXISTS idx_online_features_entity_ts
ON online_features (entity_id, event_timestamp DESC);
"""

POSTGRES_DDL = """
CREATE TABLE IF NOT EXISTS online_features (
    entity_id TEXT NOT NULL,
    event_timestamp BIGINT NOT NULL,
    amount_imputed DOUBLE PRECISION NOT NULL,
    merchant_category_imputed TEXT NOT NULL,
    channel_imputed TEXT NOT NULL,
    rolling_amount_mean_3 DOUBLE PRECISION NOT NULL,
    rolling_amount_sum_3 DOUBLE PRECISION NOT NULL,
    rolling_amount_mean_3600s DOUBLE PRECISION NOT NULL,
    merchant_category_hash BIGINT NOT NULL,
    channel_hash BIGINT NOT NULL,
    category_channel_cross_hash BIGINT NOT NULL,
    PRIMARY KEY (entity_id, event_timestamp)
);
CREATE INDEX IF NOT EXISTS idx_online_features_entity_ts
ON online_features (entity_id, event_timestamp DESC);
"""


class OnlineFeatureStore:
    """Low-latency online feature store supporting SQLite and PostgreSQL."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        backend: Optional[str] = None,
        sqlite_path: Optional[Path] = None,
        postgres_dsn: Optional[str] = None,
    ) -> None:
        self.config = config or get_config()
        self.backend = (backend or self.config.online_backend).lower()
        self.sqlite_path = Path(sqlite_path or self.config.sqlite_path)
        self.postgres_dsn = postgres_dsn or self.config.postgres_dsn

        if self.backend not in {"sqlite", "postgres"}:
            raise ValueError(f"Unsupported online backend: {self.backend}")

        if self.backend == "sqlite":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        self.initialize_schema()

    def _sqlite_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.sqlite_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _postgres_conn(self) -> Any:
        try:
            import psycopg
        except Exception as exc:
            raise RuntimeError(
                "PostgreSQL backend requires a loadable 'psycopg' driver."
            ) from exc
        return psycopg.connect(self.postgres_dsn)

    def initialize_schema(self) -> None:
        if self.backend == "sqlite":
            with self._sqlite_conn() as conn:
                conn.executescript(SQLITE_DDL)
                conn.commit()
        else:
            with self._postgres_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(POSTGRES_DDL)
                conn.commit()

    def upsert_records(self, records: Sequence[EntityFeatureRecord]) -> int:
        if not records:
            return 0

        rows = [
            (
                r.entity_id,
                int(r.event_timestamp),
                float(r.amount_imputed),
                r.merchant_category_imputed,
                r.channel_imputed,
                float(r.rolling_amount_mean_3),
                float(r.rolling_amount_sum_3),
                float(r.rolling_amount_mean_3600s),
                int(r.merchant_category_hash),
                int(r.channel_hash),
                int(r.category_channel_cross_hash),
            )
            for r in records
        ]

        if self.backend == "sqlite":
            sql = """
            INSERT INTO online_features (
                entity_id, event_timestamp, amount_imputed,
                merchant_category_imputed, channel_imputed,
                rolling_amount_mean_3, rolling_amount_sum_3, rolling_amount_mean_3600s,
                merchant_category_hash, channel_hash, category_channel_cross_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_id, event_timestamp) DO UPDATE SET
                amount_imputed = excluded.amount_imputed,
                merchant_category_imputed = excluded.merchant_category_imputed,
                channel_imputed = excluded.channel_imputed,
                rolling_amount_mean_3 = excluded.rolling_amount_mean_3,
                rolling_amount_sum_3 = excluded.rolling_amount_sum_3,
                rolling_amount_mean_3600s = excluded.rolling_amount_mean_3600s,
                merchant_category_hash = excluded.merchant_category_hash,
                channel_hash = excluded.channel_hash,
                category_channel_cross_hash = excluded.category_channel_cross_hash;
            """
            with self._sqlite_conn() as conn:
                conn.executemany(sql, rows)
                conn.commit()
        else:
            sql = """
            INSERT INTO online_features (
                entity_id, event_timestamp, amount_imputed,
                merchant_category_imputed, channel_imputed,
                rolling_amount_mean_3, rolling_amount_sum_3, rolling_amount_mean_3600s,
                merchant_category_hash, channel_hash, category_channel_cross_hash
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (entity_id, event_timestamp) DO UPDATE SET
                amount_imputed = EXCLUDED.amount_imputed,
                merchant_category_imputed = EXCLUDED.merchant_category_imputed,
                channel_imputed = EXCLUDED.channel_imputed,
                rolling_amount_mean_3 = EXCLUDED.rolling_amount_mean_3,
                rolling_amount_sum_3 = EXCLUDED.rolling_amount_sum_3,
                rolling_amount_mean_3600s = EXCLUDED.rolling_amount_mean_3600s,
                merchant_category_hash = EXCLUDED.merchant_category_hash,
                channel_hash = EXCLUDED.channel_hash,
                category_channel_cross_hash = EXCLUDED.category_channel_cross_hash;
            """
            with self._postgres_conn() as conn:
                with conn.cursor() as cur:
                    cur.executemany(sql, rows)
                conn.commit()

        return len(rows)

    def fetch_feature(
        self, entity_id: str, event_timestamp: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        if self.backend == "sqlite":
            if event_timestamp is not None:
                query = "SELECT * FROM online_features WHERE entity_id = ? AND event_timestamp = ?"
                params: tuple[Any, ...] = (entity_id, int(event_timestamp))
            else:
                query = (
                    "SELECT * FROM online_features WHERE entity_id = ? "
                    "ORDER BY event_timestamp DESC LIMIT 1"
                )
                params = (entity_id,)
            with self._sqlite_conn() as conn:
                cur = conn.execute(query, params)
                row = cur.fetchone()
                return dict(row) if row is not None else None
        else:
            if event_timestamp is not None:
                query = (
                    "SELECT * FROM online_features WHERE entity_id = %s AND event_timestamp = %s"
                )
                params = (entity_id, int(event_timestamp))
            else:
                query = (
                    "SELECT * FROM online_features WHERE entity_id = %s "
                    "ORDER BY event_timestamp DESC LIMIT 1"
                )
                params = (entity_id,)
            with self._postgres_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, params)
                    col_names = [desc[0] for desc in cur.description or []]
                    row = cur.fetchone()
                    if row is None:
                        return None
                    return dict(zip(col_names, row))

    def fetch_all_for_comparison(self) -> List[Dict[str, Any]]:
        if self.backend == "sqlite":
            query = "SELECT * FROM online_features ORDER BY entity_id, event_timestamp"
            with self._sqlite_conn() as conn:
                cur = conn.execute(query)
                return [dict(r) for r in cur.fetchall()]
        else:
            query = "SELECT * FROM online_features ORDER BY entity_id, event_timestamp"
            with self._postgres_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(query)
                    col_names = [desc[0] for desc in cur.description or []]
                    return [dict(zip(col_names, r)) for r in cur.fetchall()]