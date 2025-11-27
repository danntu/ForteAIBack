import os
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_fscore_support, fbeta_score

DATA_PATH = "data/merged_dataset.csv"
MODEL_DIR = "models"
STAGE1_MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model_stage1.cbm")
STAGE2_MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model_stage2.cbm")
THRESHOLDS_FILE = os.path.join(MODEL_DIR, "thresholds.txt")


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

    def calculate_velocity(group: pd.DataFrame) -> pd.DataFrame:
        group = group.set_index("transdatetime").sort_index()
        group["amount_last_10m"] = group["amount"].rolling(window="10min", closed="left").sum()
        group["count_last_10m"] = group["amount"].rolling(window="10min", closed="left").count()
        group = group.reset_index()
        return group

    groups = []
    for _, g in df.groupby("cst_dim_id", sort=False):
        groups.append(calculate_velocity(g))
    df = pd.concat(groups, axis=0)

    df["amount_last_10m"] = df["amount_last_10m"].fillna(0)
    df["count_last_10m"] = df["count_last_10m"].fillna(0)

    df = df.sort_values(["cst_dim_id", "transdatetime"])
    if "direction" in df.columns:
        df["user_recipient_count"] = df.groupby(["cst_dim_id", "direction"]).cumcount() + 1
        df["is_new_recipient"] = (df["user_recipient_count"] == 1).astype(int)

    return df


def build_feature_matrix(df: pd.DataFrame):
    exclude_cols = ["cst_dim_id", "transdate", "transdatetime", "target", "docno", "transdate_dt"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    cat_features = [c for c in ["direction", "last_phone_model_categorical", "last_os_categorical"] if c in feature_cols]
    for col in cat_features:
        df[col] = df[col].fillna("Unknown").astype(str)
    X = df[feature_cols]
    y = df["target"].astype(int)
    return X, y, feature_cols, cat_features


def train_and_evaluate():
    if not os.path.exists(DATA_PATH):
        print(f"Файл {DATA_PATH} не найден. Сначала запустите data_prep.py")
        return

    df = pd.read_csv(DATA_PATH)
    df = prepare_features(df)
    X, y, feature_cols, cat_features = build_feature_matrix(df)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, random_state=42, stratify=y_trainval
    )

    fraud_indices = y_train[y_train == 1].index
    X_fraud = X_train.loc[fraud_indices].copy()
    y_fraud = y_train.loc[fraud_indices].copy()

    if len(X_fraud) > 0:
        X_smurf = X_fraud.copy()
        X_smurf["amount"] = 1000.0
        if "daily_amount_sum" in X_smurf.columns and "daily_trans_count" in X_smurf.columns:
            X_smurf["daily_trans_count"] = X_smurf["daily_amount_sum"] / X_smurf["amount"]
            X_smurf["daily_avg_amount"] = X_smurf["amount"]
        X_aug_list = [X_train]
        y_aug_list = [y_train]
        for _ in range(10):
            X_aug_list.append(X_smurf)
            y_aug_list.append(y_fraud)
        X_train = pd.concat(X_aug_list, axis=0)
        y_train = pd.concat(y_aug_list, axis=0)

    print(f"Train size: {X_train.shape}, val size: {X_val.shape}, test size: {X_test.shape}")
    print(f"Фроды в test: {int(y_test.sum())}")

    model1 = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        cat_features=cat_features,
        auto_class_weights="Balanced",
        verbose=100,
        allow_writing_files=False,
        random_seed=42,
    )
    model1.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)

    y_proba1_val = model1.predict_proba(X_val)[:, 1]
    thresholds = sorted(set(y_proba1_val), reverse=True)
    thresholds = [1.0] + thresholds + [0.0]
    thresh1 = 0.0
    for t in thresholds:
        y_pred_t = (y_proba1_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred_t).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if recall >= 1.0:
            thresh1 = t
            break

    y_proba1_trainval = model1.predict_proba(X_trainval)[:, 1]
    mask_stage1_trainval = y_proba1_trainval >= thresh1
    X_stage2 = X_trainval[mask_stage1_trainval]
    y_stage2 = y_trainval[mask_stage1_trainval]

    if len(X_stage2) == 0:
        print("Stage 1 отфильтровал все объекты, Stage 2 обучить нельзя")
        return

    model2 = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=4,
        cat_features=cat_features,
        auto_class_weights="Balanced",
        verbose=100,
        allow_writing_files=False,
        random_seed=42,
    )
    model2.fit(X_stage2, y_stage2)

    mask_stage1_val = y_proba1_val >= thresh1
    y_proba2_val = None
    y_val_stage2 = None
    if np.any(mask_stage1_val):
        X_val_stage2 = X_val[mask_stage1_val]
        y_val_stage2 = y_val[mask_stage1_val]
        y_proba2_val = model2.predict_proba(X_val_stage2)[:, 1]

    thresh2 = 0.0
    if y_proba2_val is not None and len(y_proba2_val) > 0:
        thresholds2 = sorted(set(y_proba2_val), reverse=True)
        thresholds2 = [1.0] + thresholds2 + [0.0]
        min_fps = len(y_val_stage2)
        for t in thresholds2:
            preds = (y_proba2_val >= t).astype(int)
            total_tps = int((y_val_stage2 == 1).sum())
            if total_tps == 0:
                continue
            tps_caught = int(((y_val_stage2 == 1) & (preds == 1)).sum())
            if tps_caught == total_tps:
                fps_remaining = int(((y_val_stage2 == 0) & (preds == 1)).sum())
                if fps_remaining <= min_fps:
                    min_fps = fps_remaining
                    thresh2 = t

    os.makedirs(MODEL_DIR, exist_ok=True)
    model1.save_model(STAGE1_MODEL_PATH)
    model2.save_model(STAGE2_MODEL_PATH)
    with open(THRESHOLDS_FILE, "w") as f:
        f.write(f"{thresh1}\n{thresh2}")

    start = time.perf_counter()
    y_proba1_test = model1.predict_proba(X_test)[:, 1]
    mask_stage1_test = y_proba1_test >= thresh1
    final_decision = np.zeros(len(X_test), dtype=int)
    final_proba = y_proba1_test.copy()
    if np.any(mask_stage1_test):
        X_test_stage2 = X_test[mask_stage1_test]
        y_proba2_test = model2.predict_proba(X_test_stage2)[:, 1]
        final_proba[mask_stage1_test] = y_proba2_test
        final_decision[mask_stage1_test] = (y_proba2_test >= thresh2).astype(int)
    elapsed = time.perf_counter() - start
    total_time_sec = elapsed
    time_per_sample_ms = elapsed / len(X_test) * 1000 if len(X_test) > 0 else 0.0

    tn, fp, fn, tp = confusion_matrix(y_test, final_decision).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, final_decision, average="binary", zero_division=0
    )
    fbeta = fbeta_score(y_test, final_decision, beta=0.5, zero_division=0)
    if len(np.unique(y_test)) == 2:
        roc_auc = roc_auc_score(y_test, final_proba)
    else:
        roc_auc = float("nan")

    print(f"Stage 1 threshold: {thresh1:.6f}")
    print(f"Stage 2 threshold: {thresh2:.6f}")
    print(f"Confusion matrix test: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Precision test: {precision:.4f}")
    print(f"Recall test: {recall:.4f}")
    print(f"F1 test: {f1:.4f}")
    print(f"F0.5 test: {fbeta:.4f}")
    print(f"ROC-AUC test: {roc_auc:.4f}")
    print(f"Inference total time, s: {total_time_sec:.4f}")
    print(f"Inference per sample, ms: {time_per_sample_ms:.6f}")


if __name__ == "__main__":
    train_and_evaluate()
