from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RawEventRecord(BaseModel):
    entity_id: str = Field(..., min_length=1)
    event_timestamp: int = Field(..., ge=0, description="Unix epoch timestamp in seconds")
    amount: Optional[float] = Field(default=None)
    merchant_category: Optional[str] = Field(default=None)
    channel: Optional[str] = Field(default=None)


class EntityFeatureRecord(BaseModel):
    entity_id: str
    event_timestamp: int
    amount_imputed: float
    merchant_category_imputed: str
    channel_imputed: str
    rolling_amount_mean_3: float
    rolling_amount_sum_3: float
    rolling_amount_mean_3600s: float
    merchant_category_hash: int
    channel_hash: int
    category_channel_cross_hash: int

    def to_feature_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "event_timestamp": self.event_timestamp,
            "amount_imputed": self.amount_imputed,
            "merchant_category_imputed": self.merchant_category_imputed,
            "channel_imputed": self.channel_imputed,
            "rolling_amount_mean_3": self.rolling_amount_mean_3,
            "rolling_amount_sum_3": self.rolling_amount_sum_3,
            "rolling_amount_mean_3600s": self.rolling_amount_mean_3600s,
            "merchant_category_hash": self.merchant_category_hash,
            "channel_hash": self.channel_hash,
            "category_channel_cross_hash": self.category_channel_cross_hash,
        }


class FeatureBatchRequest(BaseModel):
    records: List[RawEventRecord] = Field(..., min_length=1)
    write_offline: bool = True
    write_online: bool = True


class FeatureLookupRequest(BaseModel):
    entity_id: str = Field(..., min_length=1)
    event_timestamp: Optional[int] = Field(default=None, ge=0)
    raw_event: Optional[RawEventRecord] = Field(
        default=None,
        description="Optional raw event used to compute features on-the-fly via Rust kernels if missing in online store",
    )


class FeatureLookupResponse(BaseModel):
    entity_id: str
    source: str
    features: Dict[str, Any]


class SkewColumnReport(BaseModel):
    column: str
    dtype: str
    compared_rows: int
    mismatched_rows: int
    max_abs_diff: float
    max_rel_diff: float
    passed: bool
    sample_mismatches: List[Dict[str, Any]] = Field(default_factory=list)


class SkewValidationReport(BaseModel):
    passed: bool
    total_entities_checked: int
    atol: float
    rtol: float
    columns: List[SkewColumnReport]