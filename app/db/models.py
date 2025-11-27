from sqlalchemy import Column, Integer, String, Float, DateTime, BigInteger, Index
from app.db.base import Base


class UserProfile(Base):
    __tablename__ = "user_profiles"

    id = Column(Integer, primary_key=True, index=True)
    cst_dim_id = Column(BigInteger, index=True)
    monthly_os_changes = Column(Float, default=0.0)
    monthly_phone_model_changes = Column(Float, default=0.0)
    last_phone_model_categorical = Column(String, default="Unknown")
    last_os_categorical = Column(String, default="Unknown")
    logins_last_7_days = Column(Float, default=0.0)
    logins_last_30_days = Column(Float, default=0.0)
    login_frequency_7d = Column(Float, default=0.0)
    login_frequency_30d = Column(Float, default=0.0)
    freq_change_7d_vs_mean = Column(Float, default=0.0)
    logins_7d_over_30d_ratio = Column(Float, default=0.0)
    avg_login_interval_30d = Column(Float, default=0.0)
    std_login_interval_30d = Column(Float, default=0.0)
    var_login_interval_30d = Column(Float, default=0.0)
    ewm_login_interval_7d = Column(Float, default=0.0)
    burstiness_login_interval = Column(Float, default=0.0)
    fano_factor_login_interval = Column(Float, default=0.0)
    zscore_avg_login_interval_7d = Column(Float, default=0.0)
    updated_at = Column(DateTime, index=True)

class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    cst_dim_id = Column(BigInteger, index=True)
    amount = Column(Float)
    transdatetime = Column(DateTime, index=True)
    direction = Column(String)
    docno = Column(String, nullable=True)
    target = Column(Integer, nullable=True)
    state = Column(String, default="NEW", index=True)

    __table_args__ = (
        Index('idx_cst_time', 'cst_dim_id', 'transdatetime'),
        Index('idx_state', 'state'),
    )
