import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy import text, desc
from datetime import datetime, timedelta
from app.db.models import UserProfile, Transaction
from app.ml.engine import ml_engine


def process_transaction(db: Session, tx_data):
    current_time = pd.to_datetime(tx_data.transdatetime)

    profile = db.query(UserProfile) \
        .filter(UserProfile.cst_dim_id == tx_data.cst_dim_id) \
        .order_by(desc(UserProfile.updated_at)) \
        .first()

    if not profile:
        profile_dict = {col: 0 for col in ml_engine.model_s1.feature_names_}
        profile_dict['last_phone_model_categorical'] = "Unknown"
        profile_dict['last_os_categorical'] = "Unknown"
    else:
        profile_dict = profile.__dict__.copy()
        if '_sa_instance_state' in profile_dict:
            del profile_dict['_sa_instance_state']

    time_limit = current_time - timedelta(minutes=10)
    query = text("""
        SELECT COALESCE(SUM(amount), 0), COUNT(*) 
        FROM transactions 
        WHERE cst_dim_id = :uid AND transdatetime >= :lim
    """)
    res = db.execute(query, {"uid": tx_data.cst_dim_id, "lim": time_limit}).fetchone()
    amt_10m, cnt_10m = res

    features = profile_dict.copy()
    features['amount'] = tx_data.amount
    features['amount_last_10m'] = float(amt_10m)
    features['count_last_10m'] = float(cnt_10m)
    features['hour'] = current_time.hour
    features['day_of_week'] = current_time.dayofweek
    features['transdate_dt'] = current_time.normalize()

    features['daily_amount_sum'] = features.get('daily_amount_sum', 0) + tx_data.amount
    features['daily_trans_count'] = features.get('daily_trans_count', 0) + 1
    if features['daily_trans_count'] > 0:
        features['daily_avg_amount'] = features['daily_amount_sum'] / features['daily_trans_count']

    features['direction'] = tx_data.direction
    features['last_phone_model_categorical'] = tx_data.last_phone_model_categorical
    features['last_os_categorical'] = tx_data.last_os_categorical

    df_input = pd.DataFrame([features])

    status, score = ml_engine.predict(df_input)

    new_tx = Transaction(
        cst_dim_id=tx_data.cst_dim_id,
        amount=tx_data.amount,
        transdatetime=current_time,
        direction=tx_data.direction,
        target=None
    )
    db.add(new_tx)
    db.commit()

    return status, score