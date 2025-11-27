import pandas as pd
import sys
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.append(os.getcwd())
from app.core.config import settings
from app.db.models import UserProfile, Transaction

FILE_TRANS = 'data/транзакции_в_Мобильном_интернет_Банкинге.csv'
FILE_FEATS = 'data/поведенческие_паттерны_клиентов_3.csv'


def clean_currency(x):
    if pd.isna(x): return 0.0
    x = str(x).strip().replace(' ', '').replace("'", "").replace('"', "")
    x = x.replace(',', '.')
    try:
        return float(x)
    except:
        return 0.0


def clean_target(x):
    if pd.isna(x): return None
    try:
        val = int(float(str(x).replace(',', '.').strip()))
        return val if val in [0, 1] else 0
    except:
        return 0


def smart_read(filepath):
    encodings = ['cp1251', 'utf-8', 'latin1']
    separators = [';', ',']
    for enc in encodings:
        for sep in separators:
            try:
                df = pd.read_csv(filepath, sep=sep, encoding=enc, header=1, nrows=5)
                if len(df.columns) > 1:
                    print(f"Reading {filepath} with enc={enc}, sep='{sep}'")
                    return pd.read_csv(filepath, sep=sep, encoding=enc, header=1)
            except:
                continue
    return None


def ingest_data():
    engine = create_engine(settings.DATABASE_URL)
    Session = sessionmaker(bind=engine)
    session = Session()

    print("--- Start Ingesting User Profiles (FULL HISTORY) ---")
    df_feats = smart_read(FILE_FEATS)
    if df_feats is not None:
        df_feats.columns = df_feats.columns.str.strip()

        df_feats['cst_dim_id'] = pd.to_numeric(df_feats['cst_dim_id'], errors='coerce')

        if 'transdate' in df_feats.columns:
            df_feats['transdate'] = pd.to_datetime(df_feats['transdate'], errors='coerce')

        initial_len = len(df_feats)
        df_feats = df_feats.dropna(subset=['cst_dim_id', 'transdate'])
        print(f"Dropped {initial_len - len(df_feats)} rows with missing ID/Date.")

        numeric_cols = [
            'monthly_os_changes', 'monthly_phone_model_changes',
            'logins_last_7_days', 'logins_last_30_days',
            'login_frequency_7d', 'login_frequency_30d',
            'freq_change_7d_vs_mean', 'logins_7d_over_30d_ratio',
            'avg_login_interval_30d', 'std_login_interval_30d',
            'var_login_interval_30d', 'ewm_login_interval_7d',
            'burstiness_login_interval', 'fano_factor_login_interval',
            'zscore_avg_login_interval_7d'
        ]

        for col in numeric_cols:
            if col in df_feats.columns:
                df_feats[col] = df_feats[col].apply(clean_currency)

        print(f"Loading {len(df_feats)} profile records...")

        profiles_data = []
        for _, row in df_feats.iterrows():
            profiles_data.append(UserProfile(
                cst_dim_id=int(row['cst_dim_id']),
                monthly_os_changes=row.get('monthly_os_changes', 0),
                monthly_phone_model_changes=row.get('monthly_phone_model_changes', 0),
                last_phone_model_categorical=str(row.get('last_phone_model_categorical', 'Unknown')),
                last_os_categorical=str(row.get('last_os_categorical', 'Unknown')),
                logins_last_7_days=row.get('logins_last_7_days', 0),
                logins_last_30_days=row.get('logins_last_30_days', 0),
                login_frequency_7d=row.get('login_frequency_7d', 0),
                login_frequency_30d=row.get('login_frequency_30d', 0),
                freq_change_7d_vs_mean=row.get('freq_change_7d_vs_mean', 0),
                logins_7d_over_30d_ratio=row.get('logins_7d_over_30d_ratio', 0),
                avg_login_interval_30d=row.get('avg_login_interval_30d', 0),
                std_login_interval_30d=row.get('std_login_interval_30d', 0),
                var_login_interval_30d=row.get('var_login_interval_30d', 0),
                ewm_login_interval_7d=row.get('ewm_login_interval_7d', 0),
                burstiness_login_interval=row.get('burstiness_login_interval', 0),
                fano_factor_login_interval=row.get('fano_factor_login_interval', 0),
                zscore_avg_login_interval_7d=row.get('zscore_avg_login_interval_7d', 0),
                updated_at=row['transdate']
            ))

        session.query(UserProfile).delete()
        session.bulk_save_objects(profiles_data)
        session.commit()
        print(f"✅ Inserted {len(profiles_data)} profiles.")

    print("--- Start Ingesting Transactions (With TARGET) ---")
    df_trans = smart_read(FILE_TRANS)
    if df_trans is not None:
        df_trans.columns = df_trans.columns.str.strip()

        df_trans['cst_dim_id'] = pd.to_numeric(df_trans['cst_dim_id'], errors='coerce')

        df_trans['transdatetime'] = pd.to_datetime(df_trans['transdatetime'], errors='coerce')
        df_trans['amount'] = df_trans['amount'].apply(clean_currency)

        if 'target' in df_trans.columns:
            df_trans['target'] = df_trans['target'].apply(clean_target)
        else:
            df_trans['target'] = None

        df_trans = df_trans.dropna(subset=['transdatetime', 'cst_dim_id'])

        trans_data = []
        for _, row in df_trans.iterrows():
            target_val = row['target']
            if target_val == 0:
                state_val = "PROCESSED"
            elif target_val == 1:
                state_val = "PROCESSED"
            else:
                state_val = "NEW"

            trans_data.append(Transaction(
                cst_dim_id=int(row['cst_dim_id']),
                amount=float(row['amount']),
                transdatetime=row['transdatetime'],
                direction=str(row.get('direction', 'Unknown')),
                docno=str(row.get('docno', '')),
                target=target_val,
                state=state_val
            ))

        session.query(Transaction).delete()
        session.bulk_save_objects(trans_data)
        session.commit()
        print(f"✅ Inserted {len(trans_data)} transactions.")

    session.close()


if __name__ == "__main__":
    ingest_data()