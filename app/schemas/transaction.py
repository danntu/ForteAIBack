from pydantic import BaseModel
from typing import Optional, Dict


class TransactionRequest(BaseModel):
    cst_dim_id: int
    amount: float
    transdatetime: str
    direction: str = "Unknown"


class FraudResponse(BaseModel):
    status: str
    risk_score: float
    message: str
    transaction_id: Optional[int] = None


class ShapExplanation(BaseModel):
    expected_value: float
    shap_values: Dict[str, float]


class FraudExplainResponse(FraudResponse):
    explanation: ShapExplanation


class ThresholdUpdateRequest(BaseModel):
    stage1_threshold: float
    stage2_threshold: float


class ModelMetrics(BaseModel):
    precision: float
    recall: float
    f1_score: float
    f_beta: float
    roc_auc: float
    inference_time_ms: float
    thresholds: Dict[str, float]
    shap_values: Dict[str, float]
    model_version: str
    last_training: str
