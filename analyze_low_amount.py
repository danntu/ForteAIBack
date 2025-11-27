import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

DATA_PATH = "data/merged_dataset.csv"
MODEL_PATH_STAGE1 = "models/fraud_model_stage1.cbm"
MODEL_PATH_STAGE2 = "models/fraud_model_stage2.cbm"
THRESHOLDS_FILE = "models/thresholds.txt"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["transdatetime"] = pd.to_datetime(df["transdatetime"])
    df["hour"] = df["transdatetime"].dt.hour
    df["day_of_week"] = df["transdatetime"].dt.dayofweek
    df = df.sort_values(["cst_dim_id", "transdatetime"])
    df["transdate_dt"] = pd.to_datetime(df["transdate"])
    daily_stats = df.groupby(["cst_dim_id", "transdate_dt"]).agg(
        daily_amount_sum=("amount", "sum"),
        daily_trans_count=("amount", "count"),
    ).reset_index()
    df = pd.merge(df, daily_stats, on=["cst_dim_id", "transdate_dt"], how="left")
    df["daily_avg_amount"] = df["daily_amount_sum"] / df["daily_trans_count"]
    df = df.sort_values(["cst_dim_id", "transdatetime"])

    def calculate_velocity(group: pd.DataFrame) -> pd.DataFrame:
        group = group.set_index("transdatetime").sort_index()
        group["amount_last_10m"] = group["amount"].rolling(window="10min", closed="left").sum()
        group["count_last_10m"] = group["amount"].rolling(window="10min", closed="left").count()
        group = group.reset_index()
        return group

    df = df.groupby("cst_dim_id", group_keys=False).apply(calculate_velocity)
    df["amount_last_10m"] = df["amount_last_10m"].fillna(0)
    df["count_last_10m"] = df["count_last_10m"].fillna(0)
    return df


def analyze_low_amount():
    print("--- Loading Data ---")
    df = pd.read_csv(DATA_PATH)
    df = prepare_features(df)

    exclude_cols = ["cst_dim_id", "transdate", "transdatetime", "target", "docno", "transdate_dt"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    cat_features = [c for c in ["direction", "last_phone_model_categorical", "last_os_categorical"] if c in feature_cols]
    for col in cat_features:
        df[col] = df[col].fillna("Unknown").astype(str)

    X = df[feature_cols]
    y = df["target"].astype(int)

    model1 = CatBoostClassifier()
    model1.load_model(MODEL_PATH_STAGE1)
    model2 = CatBoostClassifier()
    model2.load_model(MODEL_PATH_STAGE2)

    with open(THRESHOLDS_FILE, "r") as f:
        lines = f.readlines()
        thresh1 = float(lines[0].strip())
        thresh2 = float(lines[1].strip())

    y_proba1 = model1.predict_proba(X)[:, 1]
    stage1_flags = y_proba1 >= thresh1

    final_decision = np.zeros(len(df), dtype=int)
    if np.any(stage1_flags):
        X_stage2 = X[stage1_flags]
        y_proba2 = model2.predict_proba(X_stage2)[:, 1]
        stage2_flags = (y_proba2 >= thresh2).astype(int)
        final_decision[stage1_flags] = stage2_flags

    df["final_decision"] = final_decision

    fraudsters = df[df["target"] == 1]
    print(f"Total Fraudsters: {len(fraudsters)}")
    if len(fraudsters) > 0:
        print(f"Min Amount: {fraudsters['amount'].min()}")
        print(f"Max Amount: {fraudsters['amount'].max()}")
        print(f"Median Amount: {fraudsters['amount'].median()}")

    low_amount_fraud = fraudsters[fraudsters["amount"] <= 5000]
    print(f"Fraudsters with Amount <= 5000: {len(low_amount_fraud)}")
    if len(low_amount_fraud) > 0:
        caught = low_amount_fraud[low_amount_fraud["final_decision"] == 1]
        print(f"Caught: {len(caught)} / {len(low_amount_fraud)}")
        if len(caught) < len(low_amount_fraud):
            print("Missed low-amount fraud examples:")
            print(
                low_amount_fraud[low_amount_fraud["final_decision"] == 0][
                    ["amount", "target", "final_decision"]
                ].head()
            )

    print("\n--- Smurfing Simulation ---")
    X_sim_df = df.copy()
    mask_fraud = X_sim_df["target"] == 1
    if mask_fraud.any():
        X_sim_df.loc[mask_fraud, "amount"] = 1000.0
        if "daily_amount_sum" in X_sim_df.columns and "daily_trans_count" in X_sim_df.columns:
            X_sim_df.loc[mask_fraud, "daily_trans_count"] = (
                X_sim_df.loc[mask_fraud, "daily_amount_sum"] / 1000.0
            )
            X_sim_df.loc[mask_fraud, "daily_avg_amount"] = 1000.0

    X_sim = X_sim_df[feature_cols]

    y_proba1_sim = model1.predict_proba(X_sim)[:, 1]
    stage1_flags_sim = y_proba1_sim >= thresh1

    final_decision_sim = np.zeros(len(df), dtype=int)
    if np.any(stage1_flags_sim):
        X_stage2_sim = X_sim[stage1_flags_sim]
        y_proba2_sim = model2.predict_proba(X_stage2_sim)[:, 1]
        stage2_flags_sim = (y_proba2_sim >= thresh2).astype(int)
        final_decision_sim[stage1_flags_sim] = stage2_flags_sim

    caught_sim = df[(df["target"] == 1) & (final_decision_sim == 1)]
    total_fraud = len(fraudsters)
    if total_fraud > 0:
        print(
            f"Caught with Amount=1000: {len(caught_sim)} / {total_fraud} "
            f"({len(caught_sim) / total_fraud * 100:.1f}%)"
        )
    else:
        print("No fraud in dataset")


if __name__ == "__main__":
    analyze_low_amount()
