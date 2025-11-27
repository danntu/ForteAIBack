import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy import text, desc
from datetime import timedelta
from fastapi import HTTPException
from app.db.models import UserProfile, Transaction
from app.ml.engine import ml_engine


def build_features_frame(db: Session, tx_data):
    current_time = pd.to_datetime(tx_data.transdatetime)
    profile = (
        db.query(UserProfile)
        .filter(UserProfile.cst_dim_id == tx_data.cst_dim_id)
        .order_by(desc(UserProfile.updated_at))
        .first()
    )
    if not profile:
        raise HTTPException(
            status_code=404,
            detail=f"User with ID {tx_data.cst_dim_id} not found.",
        )
    profile_dict = profile.__dict__.copy()
    if "_sa_instance_state" in profile_dict:
        del profile_dict["_sa_instance_state"]
    time_limit_10m = current_time - timedelta(minutes=10)
    query_10m = text(
        """
        SELECT COALESCE(SUM(amount), 0), COUNT(*)
        FROM transactions
        WHERE cst_dim_id = :uid AND transdatetime >= :lim AND transdatetime <= :cur
    """
    )
    res_10m = db.execute(
        query_10m,
        {"uid": tx_data.cst_dim_id, "lim": time_limit_10m, "cur": current_time},
    ).fetchone()
    hist_amt_10m, hist_cnt_10m = res_10m
    amount_last_10m = float(hist_amt_10m) + tx_data.amount
    count_last_10m = float(hist_cnt_10m) + 1
    start_of_day = current_time.normalize()
    query_daily = text(
        """
        SELECT COALESCE(SUM(amount), 0), COUNT(*)
        FROM transactions
        WHERE cst_dim_id = :uid AND transdatetime >= :start_day AND transdatetime <= :cur
    """
    )
    res_daily = db.execute(
        query_daily,
        {"uid": tx_data.cst_dim_id, "start_day": start_of_day, "cur": current_time},
    ).fetchone()
    hist_daily_sum, hist_daily_cnt = res_daily
    daily_amount_sum = float(hist_daily_sum) + tx_data.amount
    daily_trans_count = float(hist_daily_cnt) + 1
    daily_avg_amount = daily_amount_sum / daily_trans_count
    query_recipient = text(
        """
        SELECT COUNT(*)
        FROM transactions
        WHERE cst_dim_id = :uid AND direction = :direction AND transdatetime < :cur
    """
    )
    hist_rec_cnt = db.execute(
        query_recipient,
        {
            "uid": tx_data.cst_dim_id,
            "direction": tx_data.direction,
            "cur": current_time,
        },
    ).scalar()
    user_recipient_count = int(hist_rec_cnt) + 1
    is_new_recipient = 1 if hist_rec_cnt == 0 else 0
    features = profile_dict.copy()
    features["amount"] = tx_data.amount
    features["direction"] = tx_data.direction
    features["transdate_dt"] = start_of_day
    features["hour"] = current_time.hour
    features["day_of_week"] = current_time.dayofweek
    features["amount_last_10m"] = amount_last_10m
    features["count_last_10m"] = count_last_10m
    features["daily_amount_sum"] = daily_amount_sum
    features["daily_trans_count"] = daily_trans_count
    features["daily_avg_amount"] = daily_avg_amount
    features["user_recipient_count"] = float(user_recipient_count)
    features["is_new_recipient"] = float(is_new_recipient)
    df_input = pd.DataFrame([features])
    return df_input, current_time


def process_transaction(db: Session, tx_data):
    df_input, current_time = build_features_frame(db, tx_data)
    status, score = ml_engine.predict(df_input)
    final_target = None
    final_state = "PROCESSED"
    if status == "GREEN":
        final_target = 0
    elif status == "RED":
        final_target = 1
    elif status == "YELLOW":
        final_state = "YELLOW"
    new_tx = Transaction(
        cst_dim_id=tx_data.cst_dim_id,
        amount=tx_data.amount,
        transdatetime=current_time,
        direction=tx_data.direction,
        docno=f"api_{int(current_time.timestamp())}",
        target=final_target,
        state=final_state,
    )
    db.add(new_tx)
    db.commit()
    db.refresh(new_tx)
    return new_tx, status, score


def process_transaction_with_explanation(db: Session, tx_data):
    df_input, current_time = build_features_frame(db, tx_data)
    status, score, explanation = ml_engine.predict(df_input, with_shap=True)
    final_target = None
    final_state = "PROCESSED"
    if status == "GREEN":
        final_target = 0
    elif status == "RED":
        final_target = 1
    elif status == "YELLOW":
        final_state = "YELLOW"
    new_tx = Transaction(
        cst_dim_id=tx_data.cst_dim_id,
        amount=tx_data.amount,
        transdatetime=current_time,
        direction=tx_data.direction,
        docno=f"api_{int(current_time.timestamp())}",
        target=final_target,
        state=final_state,
    )
    db.add(new_tx)
    db.commit()
    db.refresh(new_tx)
    return new_tx, status, score, explanation
