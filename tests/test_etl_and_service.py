from fastapi.testclient import TestClient

from feature_store.config import FeatureStoreConfig
from feature_store.etl import BatchFeatureETL
from feature_store.offline_store import OfflineParquetStore
from feature_store.online_store import OnlineFeatureStore
from feature_store.schemas import EntityFeatureRecord, RawEventRecord
from feature_store.service import OnlineInferenceService, create_app
from feature_store.transforms import DeterministicFeatureEngine


def test_batch_etl_and_fastapi_endpoints(test_config: FeatureStoreConfig) -> None:
    engine = DeterministicFeatureEngine(config=test_config)
    offline = OfflineParquetStore(config=test_config)
    online = OnlineFeatureStore(config=test_config)
    etl = BatchFeatureETL(
        config=test_config,
        engine=engine,
        offline_store=offline,
        online_store=online,
    )

    sample = [
        RawEventRecord(entity_id="u1", event_timestamp=100, amount=10.0, merchant_category="books", channel="ios"),
        RawEventRecord(entity_id="u1", event_timestamp=200, amount=20.0, merchant_category="books", channel="ios"),
    ]
    features, report = etl.run(sample, write_mode="overwrite", validate_skew=True)
    assert len(features) == 2
    assert report is not None
    assert report.passed is True

    service = OnlineInferenceService(
        config=test_config,
        engine=engine,
        offline_store=offline,
        online_store=online,
    )
    app = create_app(service)
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    lookup_resp = client.post(
        "/v1/features/lookup",
        json={"entity_id": "u1", "event_timestamp": 200},
    )
    assert lookup_resp.status_code == 200
    body = lookup_resp.json()
    assert body["source"] == "online_store"
    assert body["features"]["rolling_amount_mean_3"] == 15.0

    realtime_resp = client.post(
        "/v1/features/lookup",
        json={
            "entity_id": "u_new",
            "raw_event": {
                "entity_id": "u_new",
                "event_timestamp": 500,
                "amount": 45.0,
                "merchant_category": "games",
                "channel": "web",
            },
        },
    )
    assert realtime_resp.status_code == 200
    rt_body = realtime_resp.json()
    assert rt_body["source"] == "rust_realtime_compute"

    # Real-time computed record only exists in online store until materialized offline
    skew_before_sync = client.get("/v1/skew/validate")
    assert skew_before_sync.status_code == 200
    assert skew_before_sync.json()["passed"] is False

    # Materialize the real-time record into offline Parquet and re-validate zero skew
    offline.write_records([EntityFeatureRecord(**rt_body["features"])], mode="append")
    skew_after_sync = client.get("/v1/skew/validate")
    assert skew_after_sync.status_code == 200
    assert skew_after_sync.json()["passed"] is True