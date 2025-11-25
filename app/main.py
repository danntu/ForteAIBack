from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.schemas.transaction import TransactionRequest, FraudResponse
from app.services.fraud import process_transaction

app = FastAPI(title="Professional Anti-Fraud API")


@app.post("/api/v1/predict", response_model=FraudResponse)
def predict(tx: TransactionRequest, db: Session = Depends(get_db)):
    status, score = process_transaction(db, tx)

    msg_map = {
        "GREEN": "Transaction Approved",
        "YELLOW": "Additional Verification Required",
        "RED": "Transaction Blocked"
    }

    return {
        "status": status,
        "risk_score": score,
        "message": msg_map.get(status, "Unknown")
    }


@app.get("/health")
def health():
    return {"status": "ok"}