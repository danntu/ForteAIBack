from pydantic import BaseModel

class TransactionRequest(BaseModel):
    cst_dim_id: int
    amount: float
    transdatetime: str
    direction: str = "Unknown"

class FraudResponse(BaseModel):
    status: str
    risk_score: float
    message: str