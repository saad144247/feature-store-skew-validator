import argparse
import json
from typing import List, Optional, Sequence

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.offline_store import OfflineParquetStore
from feature_store.online_store import OnlineFeatureStore
from feature_store.schemas import EntityFeatureRecord, RawEventRecord, SkewValidationReport
from feature_store.skew_validator import SkewParityValidator
from feature_store.transforms import DeterministicFeatureEngine


class BatchFeatureETL:
    """Batch ETL pipeline running identical Rust feature transformations for offline and online stores."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        engine: Optional[DeterministicFeatureEngine] = None,
        offline_store: Optional[OfflineParquetStore] = None,
        online_store: Optional[OnlineFeatureStore] = None,
    ) -> None:
        self.config = config or get_config()
        self.engine = engine or DeterministicFeatureEngine(config=self.config)
        self.offline_store = offline_store or OfflineParquetStore(config=self.config)
        self.online_store = online_store or OnlineFeatureStore(config=self.config)

    def run(
        self,
        records: Sequence[RawEventRecord],
        write_mode: str = "overwrite",
        validate_skew: bool = True,
    ) -> tuple[List[EntityFeatureRecord], Optional[SkewValidationReport]]:
        ordered_records = sorted(
            records,
            key=lambda r: (r.entity_id, r.event_timestamp),
        )
        features = self.engine.transform_records(ordered_records)
        self.offline_store.write_records(features, mode=write_mode)
        self.online_store.upsert_records(features)

        report: Optional[SkewValidationReport] = None
        if validate_skew:
            validator = SkewParityValidator(
                offline_store=self.offline_store,
                online_store=self.online_store,
                config=self.config,
            )
            report = validator.validate()

        return features, report


def default_sample_events() -> List[RawEventRecord]:
    base_ts = 1735689600
    return [
        RawEventRecord(
            entity_id="user_101",
            event_timestamp=base_ts,
            amount=25.50,
            merchant_category="groceries",
            channel="mobile_app",
        ),
        RawEventRecord(
            entity_id="user_101",
            event_timestamp=base_ts + 300,
            amount=None,
            merchant_category="groceries",
            channel="mobile_app",
        ),
        RawEventRecord(
            entity_id="user_101",
            event_timestamp=base_ts + 900,
            amount=74.50,
            merchant_category=None,
            channel="web",
        ),
        RawEventRecord(
            entity_id="user_202",
            event_timestamp=base_ts + 120,
            amount=120.00,
            merchant_category="electronics",
            channel="web",
        ),
        RawEventRecord(
            entity_id="user_202",
            event_timestamp=base_ts + 600,
            amount=80.00,
            merchant_category="electronics",
            channel=None,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch ETL and offline/online skew check.")
    parser.add_argument("--mode", choices=["overwrite", "append"], default="overwrite")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    cfg = get_config()
    cfg.ensure_directories()
    etl = BatchFeatureETL(config=cfg)
    features, report = etl.run(
        default_sample_events(),
        write_mode=args.mode,
        validate_skew=not args.skip_validation,
    )
    print(f"Processed {len(features)} feature records into {cfg.parquet_path} and {cfg.online_backend}.")
    if report is not None:
        print(json.dumps(report.model_dump(), indent=2))


if __name__ == "__main__":
    main()