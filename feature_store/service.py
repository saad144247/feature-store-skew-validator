from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException

from feature_store.config import FeatureStoreConfig, get_config
from feature_store.offline_store import OfflineParquetStore
from feature_store.online_store import OnlineFeatureStore
from feature_store.schemas import (
    EntityFeatureRecord,
    FeatureBatchRequest,
    FeatureLookupRequest,
    FeatureLookupResponse,
    RawEventRecord,
    SkewValidationReport,
)
from feature_store.skew_validator import SkewParityValidator
from feature_store.transforms import DeterministicFeatureEngine


class OnlineInferenceService:
    """Real-time feature serving and deterministic Rust transformation handler."""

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
        self._entity_history: Dict[str, List[RawEventRecord]] = {}

    def ingest_batch(self, request: FeatureBatchRequest) -> Dict[str, object]:
        for rec in request.records:
            self._entity_history.setdefault(rec.entity_id, []).append(rec)

        ordered = sorted(request.records, key=lambda r: (r.entity_id, r.event_timestamp))
        features: List[EntityFeatureRecord] = self.engine.transform_records(ordered)

        if request.write_offline:
            self.offline_store.write_records(features, mode="append")
        if request.write_online:
            self.online_store.upsert_records(features)

        return {
            "ingested_count": len(features),
            "write_offline": request.write_offline,
            "write_online": request.write_online,
        }

    def lookup_features(self, request: FeatureLookupRequest) -> FeatureLookupResponse:
        stored = self.online_store.fetch_feature(
            entity_id=request.entity_id,
            event_timestamp=request.event_timestamp,
        )
        if stored is not None:
            return FeatureLookupResponse(
                entity_id=request.entity_id,
                source="online_store",
                features=stored,
            )

        if request.raw_event is not None:
            history = self._entity_history.get(request.entity_id, [])
            computed = self.engine.transform_single_with_history(
                current_event=request.raw_event,
                history_events=history,
            )
            self._entity_history.setdefault(request.entity_id, []).append(request.raw_event)
            self.online_store.upsert_records([computed])
            return FeatureLookupResponse(
                entity_id=request.entity_id,
                source="rust_realtime_compute",
                features=computed.to_feature_dict(),
            )

        raise KeyError(
            f"No features found in online store for entity_id={request.entity_id!r} "
            f"and no raw_event supplied for real-time computation."
        )

    def validate_skew(self) -> SkewValidationReport:
        validator = SkewParityValidator(
            offline_store=self.offline_store,
            online_store=self.online_store,
            config=self.config,
        )
        return validator.validate()


def create_app(service: Optional[OnlineInferenceService] = None) -> FastAPI:
    app = FastAPI(
        title="High-Throughput Feature Store & Skew Validator",
        version="0.1.0",
    )
    inf_service = service or OnlineInferenceService()

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "backend": inf_service.config.online_backend}

    @app.post("/v1/features/batch")
    def batch_ingest(payload: FeatureBatchRequest) -> Dict[str, object]:
        return inf_service.ingest_batch(payload)

    @app.post("/v1/features/lookup", response_model=FeatureLookupResponse)
    def feature_lookup(payload: FeatureLookupRequest) -> FeatureLookupResponse:
        try:
            return inf_service.lookup_features(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/skew/validate", response_model=SkewValidationReport)
    def skew_validate() -> SkewValidationReport:
        return inf_service.validate_skew()

    return app


app = create_app()