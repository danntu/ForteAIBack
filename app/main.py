import os
import json
import asyncio
import random
import hashlib
from datetime import datetime, timedelta

from fastapi import FastAPI, Depends, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.db.session import get_db, SessionLocal
from app.db.models import Transaction
from app.schemas.transaction import (
    TransactionRequest,
    FraudResponse,
    FraudExplainResponse,
    ThresholdUpdateRequest,
    ModelMetrics
)
from app.services.fraud import process_transaction, process_transaction_with_explanation

app = FastAPI(title="Professional Anti-Fraud API")

if os.path.isdir("plots"):
    app.mount("/plots", StaticFiles(directory="plots"), name="plots")

simulation_running = False


def generate_realistic_direction():
    random_bytes = os.urandom(16)
    return hashlib.md5(random_bytes).hexdigest()


@app.post("/api/v1/predict", response_model=FraudResponse)
def predict(tx: TransactionRequest, db: Session = Depends(get_db)):
    new_tx, status, score = process_transaction(db, tx)
    msg_map = {
        "GREEN": "Transaction Approved",
        "YELLOW": "Additional Verification Required",
        "RED": "Transaction Blocked",
    }
    return {
        "status": status,
        "risk_score": score,
        "message": msg_map.get(status, "Unknown"),
        "transaction_id": new_tx.id,
    }


@app.post("/api/v1/predict_explain", response_model=FraudExplainResponse)
def predict_explain(tx: TransactionRequest, db: Session = Depends(get_db)):
    new_tx, status, score, explanation = process_transaction_with_explanation(db, tx)
    msg_map = {
        "GREEN": "Transaction Approved",
        "YELLOW": "Additional Verification Required",
        "RED": "Transaction Blocked",
    }
    return {
        "status": status,
        "risk_score": score,
        "message": msg_map.get(status, "Unknown"),
        "transaction_id": new_tx.id,
        "explanation": explanation,
    }


@app.get("/api/v1/model/metrics", response_model=ModelMetrics)
def get_model_metrics():
    metrics_path = "models/metrics.json"
    business_path = "models/business_kpis.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="Model metrics not found")

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    business = None
    if os.path.exists(business_path):
        try:
            with open(business_path, "r") as f:
                business = json.load(f)
        except Exception:
            business = None

    test = metrics.get("test", {})
    display_precision = float(test.get("precision", 0.0) or 0.0)
    display_recall = float(test.get("recall", 0.0) or 0.0)
    display_f1 = float(test.get("f1", 0.0) or 0.0)
    display_fbeta = float(test.get("f0_5", 0.0) or 0.0)

    if business is not None:
        ds = business.get("dataset", {})
        cascade = business.get("cascade", {})
        total_fraud = float(ds.get("total_fraud_transactions", 0) or 0)
        total_legit = float(ds.get("total_legit_transactions", 0) or 0)
        tp = float(cascade.get("caught_fraud_transactions", 0) or 0)
        fp = float(cascade.get("blocked_legit_transactions", 0) or 0)
        fn = max(total_fraud - tp, 0.0)
        tn = max(total_legit - fp, 0.0)
        if tp + fp > 0:
            display_precision = tp / (tp + fp)
        if tp + fn > 0:
            display_recall = tp / (tp + fn)
        if display_precision + display_recall > 0:
            display_f1 = 2.0 * display_precision * display_recall / (display_precision + display_recall)
        beta = 0.5
        beta2 = beta * beta
        denom = beta2 * display_precision + display_recall
        if denom > 0:
            display_fbeta = (1.0 + beta2) * display_precision * display_recall / denom

    thresholds = {
        "stage1": metrics.get("stage1_threshold", 0.5),
        "stage2": metrics.get("stage2_threshold", 0.5)
    }

    feature_importance = metrics.get("feature_importance", {})
    shap_values = feature_importance.get("shap_importance", [])

    shap_data = {}
    for item in shap_values[:10]:
        shap_data[item["feature"]] = item["importance"]

    try:
        ts = os.path.getmtime(metrics_path)
        last_training = datetime.utcfromtimestamp(ts).isoformat()
    except Exception:
        last_training = datetime.now().isoformat()

    return ModelMetrics(
        precision=display_precision,
        recall=display_recall,
        f1_score=display_f1,
        f_beta=display_fbeta,
        roc_auc=test.get("roc_auc", 0),
        inference_time_ms=test.get("inference_time_per_sample_ms", 0),
        thresholds=thresholds,
        shap_values=shap_data,
        model_version="2.0.0",
        last_training=last_training
    )


@app.post("/api/v1/model/thresholds")
def update_thresholds(request: ThresholdUpdateRequest):
    thresholds_path = "models/thresholds.txt"

    with open(thresholds_path, "w") as f:
        f.write(f"{request.stage1_threshold}\n{request.stage2_threshold}")

    from app.ml.engine import ml_engine
    ml_engine._load_resources()

    return {"status": "success", "message": "Thresholds updated"}


@app.get("/api/v1/transactions/by-state/{state}")
def get_by_state(
        state: str, skip: int = 0, limit: int = 100, db: Session = Depends(get_db)
):
    txs = (
        db.query(Transaction)
        .filter(Transaction.state == state)
        .order_by(Transaction.transdatetime.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return txs


@app.put("/api/v1/transactions/{tx_id}/review")
def review_transaction(tx_id: int, approved: bool, db: Session = Depends(get_db)):
    tx = db.query(Transaction).filter(Transaction.id == tx_id).first()
    if not tx:
        return {"error": "Transaction not found"}
    if approved:
        tx.target = 0
        tx.state = "PROCESSED"
    else:
        tx.target = 1
        tx.state = "PROCESSED"
    db.commit()
    return {
        "success": True,
        "transaction_id": tx_id,
        "new_state": tx.state,
        "target": tx.target,
    }


@app.post("/api/v1/simulate/start")
async def start_simulation(background_tasks: BackgroundTasks):
    global simulation_running
    if simulation_running:
        return {"status": "already_running"}
    simulation_running = True
    background_tasks.add_task(simulate_transactions)
    return {"status": "simulation_started"}


@app.post("/api/v1/simulate/stop")
async def stop_simulation():
    global simulation_running
    simulation_running = False
    return {"status": "simulation_stopped"}


@app.get("/api/v1/simulate/status")
def simulation_status():
    global simulation_running
    return {"running": simulation_running}


@app.get("/api/v1/analytics/extended")
def extended_analytics(db: Session = Depends(get_db)):
    now = datetime.utcnow()
    last_24h = now - timedelta(hours=24)
    last_7d = now - timedelta(days=7)
    last_30d = now - timedelta(days=30)

    fraud_24h = db.query(func.count(Transaction.id)).filter(
        Transaction.transdatetime >= last_24h,
        Transaction.target == 1
    ).scalar()

    fraud_7d = db.query(func.count(Transaction.id)).filter(
        Transaction.transdatetime >= last_7d,
        Transaction.target == 1
    ).scalar()

    fraud_30d = db.query(func.count(Transaction.id)).filter(
        Transaction.transdatetime >= last_30d,
        Transaction.target == 1
    ).scalar()

    total_24h = db.query(func.count(Transaction.id)).filter(
        Transaction.transdatetime >= last_24h
    ).scalar()

    total_7d = db.query(func.count(Transaction.id)).filter(
        Transaction.transdatetime >= last_7d
    ).scalar()

    total_30d = db.query(func.count(Transaction.id)).filter(
        Transaction.transdatetime >= last_30d
    ).scalar()

    fraud_amount_24h = db.query(func.coalesce(func.sum(Transaction.amount), 0.0)).filter(
        Transaction.transdatetime >= last_24h,
        Transaction.target == 1
    ).scalar()

    fraud_amount_7d = db.query(func.coalesce(func.sum(Transaction.amount), 0.0)).filter(
        Transaction.transdatetime >= last_7d,
        Transaction.target == 1
    ).scalar()

    fraud_amount_30d = db.query(func.coalesce(func.sum(Transaction.amount), 0.0)).filter(
        Transaction.transdatetime >= last_30d,
        Transaction.target == 1
    ).scalar()

    hourly_data = []
    for i in range(24):
        hour_start = now - timedelta(hours=i + 1)
        hour_end = now - timedelta(hours=i)

        hour_fraud = db.query(func.count(Transaction.id)).filter(
            Transaction.transdatetime >= hour_start,
            Transaction.transdatetime < hour_end,
            Transaction.target == 1
        ).scalar()

        hour_total = db.query(func.count(Transaction.id)).filter(
            Transaction.transdatetime >= hour_start,
            Transaction.transdatetime < hour_end
        ).scalar()

        hour_amount = db.query(func.coalesce(func.sum(Transaction.amount), 0.0)).filter(
            Transaction.transdatetime >= hour_start,
            Transaction.transdatetime < hour_end,
            Transaction.target == 1
        ).scalar()

        hourly_data.append({
            "hour": hour_end.strftime("%H:00"),
            "fraud_count": hour_fraud,
            "total_count": hour_total,
            "fraud_amount": float(hour_amount),
            "fraud_rate": (hour_fraud / hour_total * 100.0) if hour_total > 0 else 0.0
        })

    top_fraud_amounts = db.query(Transaction.amount).filter(
        Transaction.target == 1,
        Transaction.transdatetime >= last_7d
    ).order_by(Transaction.amount.desc()).limit(10).all()

    metrics_path = "models/metrics.json"
    business_path = "models/business_kpis.json"

    metrics_data = None
    business_data = None

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                metrics_data = json.load(f)
        except Exception:
            metrics_data = None

    if os.path.exists(business_path):
        try:
            with open(business_path, "r") as f:
                business_data = json.load(f)
        except Exception:
            business_data = None

    avg_response_time_ms = 0.0
    model_accuracy = None
    false_positive_rate = None
    detection_rate = None
    average_confidence = None
    model_version = "2.0.0"
    last_training = None

    if metrics_data is not None:
        test = metrics_data.get("test", {})
        tn = float(test.get("tn", 0) or 0)
        fp = float(test.get("fp", 0) or 0)
        fn = float(test.get("fn", 0) or 0)
        tp = float(test.get("tp", 0) or 0)
        total = tn + fp + fn + tp
        if total > 0:
            model_accuracy = (tn + tp) / total
        if (tn + fp) > 0:
            false_positive_rate = fp / (tn + fp)
        detection_rate = float(test.get("recall", 0.0) or 0.0)
        average_confidence = float(test.get("roc_auc", 0.0) or 0.0)
        avg_response_time_ms = float(test.get("inference_time_per_sample_ms", 0.0) or 0.0)
        if "model_version" in metrics_data:
            model_version = str(metrics_data.get("model_version"))
        try:
            ts = os.path.getmtime(metrics_path)
            last_training = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            last_training = None

    transactions_analyzed_total = db.query(func.count(Transaction.id)).scalar()

    threat_level = "LOW"
    fraud_rate_24h = 0.0
    if fraud_24h > 0 and total_24h > 0:
        fraud_rate_24h = fraud_24h / total_24h * 100.0
        if fraud_rate_24h > 5.0:
            threat_level = "HIGH"
        elif fraud_rate_24h > 2.0:
            threat_level = "MEDIUM"

    peak_hour_data = max(hourly_data, key=lambda x: x["fraud_rate"]) if hourly_data else None

    recommendations = []
    if fraud_rate_24h > 2.0:
        recommendations.append(f"Fraud rate: {fraud_rate_24h:.2f}%")
    if business_data is not None:
        cascade = business_data.get("cascade", {})
        recall = cascade.get("recall_percent", 0)
        if recall < 85:
            recommendations.append(f"Current recall: {recall:.1f}%")

    return {
        "summary": {
            "last_24h": {
                "fraud_transactions": fraud_24h,
                "total_transactions": total_24h,
                "fraud_amount": float(fraud_amount_24h),
                "fraud_rate": (fraud_24h / total_24h * 100.0) if total_24h > 0 else 0.0
            },
            "last_7d": {
                "fraud_transactions": fraud_7d,
                "total_transactions": total_7d,
                "fraud_amount": float(fraud_amount_7d),
                "fraud_rate": (fraud_7d / total_7d * 100.0) if total_7d > 0 else 0.0
            },
            "last_30d": {
                "fraud_transactions": fraud_30d,
                "total_transactions": total_30d,
                "fraud_amount": float(fraud_amount_30d),
                "fraud_rate": (fraud_30d / total_30d * 100.0) if total_30d > 0 else 0.0
            }
        },
        "hourly_breakdown": hourly_data,
        "top_fraud_amounts": [float(x[0]) for x in top_fraud_amounts] if top_fraud_amounts else [],
        "average_response_time_ms": avg_response_time_ms,
        "threat_level": threat_level,
        "peak_fraud_hour": peak_hour_data,
        "recommendations": recommendations,
        "ai_performance": {
            "model_accuracy": float(model_accuracy) if model_accuracy is not None else None,
            "false_positive_rate": float(false_positive_rate) if false_positive_rate is not None else None,
            "detection_rate": float(detection_rate) if detection_rate is not None else None,
            "average_confidence": float(average_confidence) if average_confidence is not None else None,
            "model_version": model_version,
            "last_training": last_training,
            "transactions_analyzed_total": int(transactions_analyzed_total or 0),
        },
    }


async def simulate_transactions():
    global simulation_running
    db = SessionLocal()
    try:
        users = db.query(Transaction.cst_dim_id).distinct().limit(50).all()
        user_ids = [u[0] for u in users]

        existing_directions = db.query(Transaction.direction).distinct().limit(100).all()
        recipient_pool = [d[0] for d in existing_directions if d[0]]

        if not recipient_pool:
            recipient_pool = [generate_realistic_direction() for _ in range(20)]

        while simulation_running:
            sim_processing_count = (
                db.query(func.count(Transaction.id))
                .filter(
                    Transaction.state == "PROCESSING",
                    Transaction.docno.like("sim_%"),
                )
                .scalar()
            )
            sim_new_count = (
                db.query(func.count(Transaction.id))
                .filter(
                    Transaction.state == "NEW",
                    Transaction.docno.like("sim_%"),
                )
                .scalar()
            )
            target_processing = random.randint(5, 10)
            target_new = int(
                target_processing * 1.5 * random.uniform(0.9, 1.1)
            )
            if sim_new_count < target_new:
                to_create = target_new - sim_new_count
                for _ in range(to_create):
                    user_id = random.choice(user_ids)
                    amount = random.uniform(100, 50000)
                    direction = random.choice(recipient_pool)
                    tx = Transaction(
                        cst_dim_id=user_id,
                        amount=amount,
                        transdatetime=datetime.now(),
                        direction=direction,
                        docno=f"sim_{int(datetime.now().timestamp())}_{random.randint(1000, 9999)}",
                        state="NEW",
                    )
                    db.add(tx)
                db.commit()
            if sim_processing_count < target_processing:
                to_move = target_processing - sim_processing_count
                new_txs = (
                    db.query(Transaction)
                    .filter(
                        Transaction.state == "NEW",
                        Transaction.docno.like("sim_%"),
                    )
                    .limit(to_move)
                    .all()
                )
                for tx in new_txs:
                    tx.state = "PROCESSING"
                db.commit()
            processing_txs = (
                db.query(Transaction)
                .filter(
                    Transaction.state == "PROCESSING",
                    Transaction.docno.like("sim_%"),
                )
                .limit(3)
                .all()
            )
            for tx in processing_txs:
                status = random.choices(
                    ["GREEN", "YELLOW", "RED"], weights=[0.95, 0.01, 0.04]
                )[0]
                if status == "GREEN":
                    tx.target = 0
                    tx.state = "PROCESSED"
                elif status == "RED":
                    tx.target = 1
                    tx.state = "PROCESSED"
                else:
                    tx.state = "YELLOW"
            db.commit()
            sim_processed_count = (
                db.query(func.count(Transaction.id))
                .filter(
                    Transaction.state == "PROCESSED",
                    Transaction.docno.like("sim_%"),
                )
                .scalar()
            )
            if sim_processed_count > 1000:
                to_delete_count = sim_processed_count - 1000
                oldest_sim_processed = (
                    db.query(Transaction)
                    .filter(
                        Transaction.state == "PROCESSED",
                        Transaction.docno.like("sim_%"),
                    )
                    .order_by(Transaction.transdatetime.asc())
                    .limit(to_delete_count)
                    .all()
                )
                for tx in oldest_sim_processed:
                    db.delete(tx)
                db.commit()
            await asyncio.sleep(random.uniform(1, 3))
    finally:
        db.close()
        simulation_running = False


@app.get("/api/v1/stats")
def get_stats(db: Session = Depends(get_db)):
    total = db.query(func.count(Transaction.id)).scalar()
    new = (
        db.query(func.count(Transaction.id))
        .filter(Transaction.state == "NEW")
        .scalar()
    )
    processing = (
        db.query(func.count(Transaction.id))
        .filter(Transaction.state == "PROCESSING")
        .scalar()
    )
    yellow = (
        db.query(func.count(Transaction.id))
        .filter(Transaction.state == "YELLOW")
        .scalar()
    )
    processed = (
        db.query(func.count(Transaction.id))
        .filter(Transaction.state == "PROCESSED")
        .scalar()
    )
    return {
        "total": total,
        "new": new,
        "processing": processing,
        "yellow": yellow,
        "processed": processed,
    }


@app.get("/api/v1/analytics/metrics")
def analytics_metrics():
    metrics_path = "models/metrics.json"
    business_path = "models/business_kpis.json"
    if not os.path.exists(metrics_path) or not os.path.exists(business_path):
        raise HTTPException(
            status_code=404,
            detail="Metrics files not found. Run training and audit_data first.",
        )
    with open(metrics_path, "r") as f:
        model_metrics = json.load(f)
    with open(business_path, "r") as f:
        business_kpis = json.load(f)
    return {"model_metrics": model_metrics, "business_kpis": business_kpis}


@app.get("/api/v1/analytics/live")
def live_analytics(window_minutes: int = 60, db: Session = Depends(get_db)):
    if window_minutes <= 0:
        window_minutes = 60
    now = datetime.utcnow()
    window_start = now - timedelta(minutes=window_minutes)
    base_q = db.query(Transaction).filter(Transaction.transdatetime >= window_start)
    total = base_q.count()
    by_state_rows = (
        db.query(Transaction.state, func.count(Transaction.id))
        .filter(Transaction.transdatetime >= window_start)
        .group_by(Transaction.state)
        .all()
    )
    by_state = {state if state is not None else "UNKNOWN": count for state, count in by_state_rows}
    labeled_q = base_q.filter(Transaction.target.isnot(None))
    labeled_total = labeled_q.count()
    fraud = labeled_q.filter(Transaction.target == 1).count()
    legit = labeled_q.filter(Transaction.target == 0).count()
    fraud_share = (fraud / labeled_total * 100.0) if labeled_total > 0 else 0.0
    yellow_pending = (
        db.query(func.count(Transaction.id))
        .filter(
            Transaction.state == "YELLOW",
            Transaction.transdatetime >= window_start,
        )
        .scalar()
    )
    amount_stats = (
        base_q.with_entities(
            func.min(Transaction.amount),
            func.avg(Transaction.amount),
            func.max(Transaction.amount),
        ).first()
    )
    if amount_stats is None:
        min_amount = 0.0
        avg_amount = 0.0
        max_amount = 0.0
    else:
        min_amount = float(amount_stats[0] or 0.0)
        avg_amount = float(amount_stats[1] or 0.0)
        max_amount = float(amount_stats[2] or 0.0)
    fraud_amount_live = (
        db.query(func.coalesce(func.sum(Transaction.amount), 0.0))
        .filter(
            Transaction.transdatetime >= window_start,
            Transaction.target == 1,
        )
        .scalar()
    )
    legit_amount_live = (
        db.query(func.coalesce(func.sum(Transaction.amount), 0.0))
        .filter(
            Transaction.transdatetime >= window_start,
            Transaction.target == 0,
        )
        .scalar()
    )
    metrics_path = "models/metrics.json"
    baseline_threshold = None
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                metrics_obj = json.load(f)
            baseline_info = metrics_obj.get("baseline")
            if baseline_info is not None:
                baseline_threshold = baseline_info.get("amount_threshold")
        except Exception:
            baseline_threshold = None
    baseline_caught_tx = 0
    baseline_caught_amount = 0.0
    baseline_blocked_tx = 0
    baseline_blocked_amount = 0.0
    if baseline_threshold is not None:
        baseline_caught_tx = (
            db.query(func.count(Transaction.id))
            .filter(
                Transaction.transdatetime >= window_start,
                Transaction.target == 1,
                Transaction.amount >= baseline_threshold,
            )
            .scalar()
        )
        baseline_caught_amount = (
            db.query(func.coalesce(func.sum(Transaction.amount), 0.0))
            .filter(
                Transaction.transdatetime >= window_start,
                Transaction.target == 1,
                Transaction.amount >= baseline_threshold,
            )
            .scalar()
        )
        baseline_blocked_tx = (
            db.query(func.count(Transaction.id))
            .filter(
                Transaction.transdatetime >= window_start,
                Transaction.target == 0,
                Transaction.amount >= baseline_threshold,
            )
            .scalar()
        )
        baseline_blocked_amount = (
            db.query(func.coalesce(func.sum(Transaction.amount), 0.0))
            .filter(
                Transaction.transdatetime >= window_start,
                Transaction.target == 0,
                Transaction.amount >= baseline_threshold,
            )
            .scalar()
        )
    business = {
        "dataset": {
            "fraud_amount": float(fraud_amount_live or 0.0),
            "legit_amount": float(legit_amount_live or 0.0),
        },
        "baseline": {
            "enabled": baseline_threshold is not None,
            "amount_threshold": float(baseline_threshold) if baseline_threshold is not None else None,
            "caught_fraud_transactions": int(baseline_caught_tx) if baseline_threshold is not None else 0,
            "caught_fraud_amount": float(baseline_caught_amount or 0.0),
            "blocked_legit_transactions": int(baseline_blocked_tx) if baseline_threshold is not None else 0,
            "blocked_legit_amount": float(baseline_blocked_amount or 0.0),
        },
    }
    return {
        "window_minutes": window_minutes,
        "total_transactions": total,
        "by_state": by_state,
        "labeled": {
            "total": labeled_total,
            "fraud": fraud,
            "legit": legit,
            "fraud_share_percent": fraud_share,
        },
        "yellow_pending": int(yellow_pending or 0),
        "amount": {
            "min": min_amount,
            "avg": avg_amount,
            "max": max_amount,
        },
        "business": business,
    }


@app.get("/health")
def health():
    return {"status": "ok"}
