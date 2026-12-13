from feature_store.offline_store import OfflineParquetStore
from feature_store.online_store import OnlineFeatureStore
from feature_store.schemas import RawEventRecord
from feature_store.skew_validator import SkewParityValidator
from feature_store.transforms import DeterministicFeatureEngine


def test_zero_skew_between_parquet_and_sqlite(
    engine: DeterministicFeatureEngine,
    offline_store: OfflineParquetStore,
    online_store: OnlineFeatureStore,
) -> None:
    events = [
        RawEventRecord(entity_id="e1", event_timestamp=1000, amount=50.0, merchant_category="food", channel="app"),
        RawEventRecord(entity_id="e1", event_timestamp=1200, amount=None, merchant_category="food", channel="app"),
        RawEventRecord(entity_id="e1", event_timestamp=1500, amount=100.0, merchant_category=None, channel="web"),
    ]
    records = engine.transform_records(events)
    offline_store.write_records(records, mode="overwrite")
    online_store.upsert_records(records)

    validator = SkewParityValidator(offline_store=offline_store, online_store=online_store)
    report = validator.validate()

    assert report.passed is True
    assert report.total_entities_checked == 3
    assert all(col.passed for col in report.columns)


def test_detects_skew_when_online_value_diverges(
    engine: DeterministicFeatureEngine,
    offline_store: OfflineParquetStore,
    online_store: OnlineFeatureStore,
) -> None:
    events = [
        RawEventRecord(entity_id="e1", event_timestamp=1000, amount=50.0, merchant_category="food", channel="app"),
    ]
    records = engine.transform_records(events)
    offline_store.write_records(records, mode="overwrite")

    mutated = records[0].model_copy(update={"rolling_amount_mean_3": 999.0})
    online_store.upsert_records([mutated])

    validator = SkewParityValidator(offline_store=offline_store, online_store=online_store)
    report = validator.validate()

    assert report.passed is False
    mean_col = next(c for c in report.columns if c.column == "rolling_amount_mean_3")
    assert mean_col.passed is False
    assert mean_col.mismatched_rows == 1