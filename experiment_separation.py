import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

DATA_PATH = "data/merged_dataset.csv"
MODEL_PATH = "models/fraud_model.cbm"
THRESHOLD_FILE = "models/threshold.txt"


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


def experiment():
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
    model1.load_model(MODEL_PATH)

    with open(THRESHOLD_FILE, "r") as f:
        threshold = float(f.read().strip())

    y_proba = model1.predict_proba(X)[:, 1]
    y_pred_stage1 = (y_proba >= threshold).astype(int)

    mask = y_pred_stage1 == 1
    X_filtered = X[mask].copy()
    y_filtered = y[mask].copy()

    print(f"Stage 1 flagged {len(X_filtered)} samples")
    print(f"True Fraud (TP): {int((y_filtered == 1).sum())}")
    print(f"False Alarms (FP): {int((y_filtered == 0).sum())}")

    if len(X_filtered) == 0:
        print("Nothing to separate")
        return

    model2 = CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.05,
        cat_features=cat_features,
        verbose=0,
        allow_writing_files=False,
        auto_class_weights="Balanced",
        random_seed=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model2, X_filtered, y_filtered, cv=cv, scoring="roc_auc")
    print(f"CV ROC-AUC for Stage 2: {scores.mean():.4f} (+/- {scores.std():.4f})")

    model2.fit(X_filtered, y_filtered)
    y_proba2 = model2.predict_proba(X_filtered)[:, 1]

    thresholds = sorted(set(y_proba2))
    best_thresh = 0.0
    min_fps = len(y_filtered)

    total_tps = int((y_filtered == 1).sum())
    for t in thresholds:
        preds = (y_proba2 >= t).astype(int)
        tps_caught = int(((y_filtered == 1) & (preds == 1)).sum())
        if total_tps == 0:
            continue
        if tps_caught == total_tps:
            fps_remaining = int(((y_filtered == 0) & (preds == 1)).sum())
            if fps_remaining < min_fps:
                min_fps = fps_remaining
                best_thresh = t

    original_fps = int((y_filtered == 0).sum())
    reduction = (
        (original_fps - min_fps) / original_fps * 100 if original_fps > 0 else 0.0
    )

    print(f"Best Stage 2 Threshold: {best_thresh:.6f}")
    print(f"Remaining FPs after Stage 2: {min_fps} (Original FPs: {original_fps})")
    print(f"FP reduction: {reduction:.1f}%")


if __name__ == "__main__":
    experiment()
