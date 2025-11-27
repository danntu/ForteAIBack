import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from train_model import prepare_features, build_feature_matrix

DATA_PATH = "data/merged_dataset.csv"
MODELS_DIR = "models"


def analyze_fps():
    print("Analyzing False Positives...")
    df = pd.read_csv(DATA_PATH)
    df = prepare_features(df)
    X, y, feature_cols, cat_features = build_feature_matrix(df)

    model1 = CatBoostClassifier()
    model1.load_model(f"{MODELS_DIR}/fraud_model_stage1.cbm")
    model2 = CatBoostClassifier()
    model2.load_model(f"{MODELS_DIR}/fraud_model_stage2.cbm")

    with open(f"{MODELS_DIR}/thresholds.txt", "r") as f:
        lines = f.readlines()
        thresh1 = float(lines[0].strip())
        thresh2 = float(lines[1].strip())

    y_proba1 = model1.predict_proba(X)[:, 1]
    stage1_flags = y_proba1 >= thresh1

    final_preds = np.zeros(len(df), dtype=int)
    if np.any(stage1_flags):
        X_stage2 = X[stage1_flags]
        y_proba2 = model2.predict_proba(X_stage2)[:, 1]
        stage2_flags = (y_proba2 >= thresh2).astype(int)
        final_preds[stage1_flags] = stage2_flags

    df["pred"] = final_preds

    fps = df[(df["target"] == 0) & (df["pred"] == 1)]
    tns = df[(df["target"] == 0) & (df["pred"] == 0)]

    print(f"False Positives: {len(fps)}")
    print(f"True Negatives: {len(tns)}")

    numeric_features = df[feature_cols].select_dtypes(include="number").columns
    comparison = pd.DataFrame(
        {
            "FP Mean": fps[numeric_features].mean(),
            "TN Mean": tns[numeric_features].mean(),
        }
    )
    comparison["Diff %"] = (
        (comparison["FP Mean"] - comparison["TN Mean"]) / comparison["TN Mean"].replace(0, float("nan"))
    ) * 100
    print("\nTop features by relative difference (FP vs TN):")
    print(comparison.sort_values("Diff %", ascending=False).head(10))

    if "is_new_recipient" in df.columns:
        fp_new_rec = fps["is_new_recipient"].mean() if len(fps) > 0 else 0.0
        tn_new_rec = tns["is_new_recipient"].mean() if len(tns) > 0 else 0.0
        print("\nNew recipient share:")
        print(f"FPs with new recipient: {fp_new_rec * 100:.2f}%")
        print(f"TNs with new recipient: {tn_new_rec * 100:.2f}%")


if __name__ == "__main__":
    analyze_fps()
