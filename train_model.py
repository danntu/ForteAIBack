import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, precision_score, 
    recall_score, f1_score, fbeta_score
)
import os
import time
import shap
import matplotlib.pyplot as plt

DATA_PATH = 'data/merged_dataset.csv'
MODELS_DIR = 'models'
PLOTS_DIR = 'plots'

AVG_FRAUD_AMOUNT = 5000
FP_COST = 50

def ensure_dirs():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)

def feature_engineering(df):
    df['transdatetime'] = pd.to_datetime(df['transdatetime'])
    df['hour'] = df['transdatetime'].dt.hour
    df['day_of_week'] = df['transdatetime'].dt.dayofweek
    
    df = df.sort_values(['cst_dim_id', 'transdatetime'])
    df['transdate_dt'] = pd.to_datetime(df['transdate'])
    
    daily_stats = df.groupby(['cst_dim_id', 'transdate_dt']).agg(
        daily_amount_sum=('amount', 'sum'),
        daily_trans_count=('amount', 'count')
    ).reset_index()
    
    df = pd.merge(df, daily_stats, on=['cst_dim_id', 'transdate_dt'], how='left')
    df['daily_avg_amount'] = df['daily_amount_sum'] / df['daily_trans_count']
    
    df = df.sort_values(['cst_dim_id', 'transdatetime'])
    
    def calculate_velocity(group):
        group = group.set_index('transdatetime').sort_index()
        group['amount_last_10m'] = group['amount'].rolling(window='10min', closed='left').sum()
        group['count_last_10m'] = group['amount'].rolling(window='10min', closed='left').count()
        return group.reset_index()
    
    df = df.groupby('cst_dim_id', group_keys=False).apply(calculate_velocity)
    df['amount_last_10m'] = df['amount_last_10m'].fillna(0)
    df['count_last_10m'] = df['count_last_10m'].fillna(0)

    df['user_recipient_count'] = df.groupby(['cst_dim_id', 'direction']).cumcount() + 1
    
    df['is_new_recipient'] = (df['user_recipient_count'] == 1).astype(int)
    
    exclude_cols = ['cst_dim_id', 'transdate', 'transdatetime', 'target', 'docno', 'transdate_dt']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    cat_features = ['direction', 'last_phone_model_categorical', 'last_os_categorical']
    cat_features = [c for c in cat_features if c in feature_cols]
    
    for col in cat_features:
        df[col] = df[col].fillna('Unknown').astype(str)
        
    return df, feature_cols, cat_features

def augment_data(X, y):
    fraud_indices = y[y == 1].index
    X_fraud = X.loc[fraud_indices].copy()
    y_fraud = y.loc[fraud_indices].copy()

    X_smurf = X_fraud.copy()
    if 'amount' in X_smurf.columns:
        X_smurf['amount'] = 1000 
    
    if 'daily_amount_sum' in X_smurf.columns and 'daily_trans_count' in X_smurf.columns:
        X_smurf['daily_trans_count'] = X_smurf['daily_amount_sum'] / 1000
        X_smurf['daily_avg_amount'] = 1000
        
    X_aug_list = [X]
    y_aug_list = [y]
    
    for _ in range(10):
        X_aug_list.append(X_smurf)
        y_aug_list.append(y_fraud)
        
    X_aug = pd.concat(X_aug_list)
    y_aug = pd.concat(y_aug_list)
    
    print(f"   Original size: {len(X)}, Augmented size: {len(X_aug)}")
    return X_aug, y_aug

def train_and_evaluate():
    ensure_dirs()
    
    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)
    df, feature_cols, cat_features = feature_engineering(df)
    
    X = df[feature_cols]
    y = df['target']
    
    print(f"📊 Features ({len(feature_cols)}): {feature_cols}")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )
    
    print(f"Sizes -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    X_train_aug, y_train_aug = augment_data(X_train, y_train)
    
    model1 = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        cat_features=cat_features,
        auto_class_weights='Balanced',
        verbose=100,
        allow_writing_files=False,
        random_seed=42
    )
    
    model1.fit(X_train_aug, y_train_aug, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=100)
    
    y_proba1_val = model1.predict_proba(X_val)[:, 1]
    
    thresholds = sorted(list(set(y_proba1_val)), reverse=True)
    thresh1 = 0.0
    thresholds = [1.0] + thresholds + [0.0]
    
    for t in thresholds:
        y_pred_t = (y_proba1_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred_t).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        if recall >= 0.99: 
            thresh1 = t
            break
    
    y_proba1_train = model1.predict_proba(X_train)[:, 1]
    mask_train_s1 = y_proba1_train >= thresh1
    X_train_s2 = X_train[mask_train_s1]
    y_train_s2 = y_train[mask_train_s1]
    
    print(f"Stage 1 flagged {len(X_train_s2)}/{len(X_train)} training samples.")
    
    print("\n🔥 Training Stage 2 (Filter Model)...")
    model2 = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=4,
        cat_features=cat_features,
        auto_class_weights='Balanced',
        verbose=100,
        allow_writing_files=False,
        random_seed=42
    )
    
    if len(X_train_s2) > 0:
        model2.fit(X_train_s2, y_train_s2, verbose=100)
    else:
        print("⚠️ Stage 1 filtered everything? Cannot train Stage 2.")
        return

    print("\n🎯 Tuning Stage 2 Threshold (on Validation)")
    mask_val_s1 = y_proba1_val >= thresh1
    X_val_s2 = X_val[mask_val_s1]
    y_val_s2 = y_val[mask_val_s1]
    
    thresh2 = 0.5
    
    if len(X_val_s2) > 0:
        y_proba2_val = model2.predict_proba(X_val_s2)[:, 1]
        thresholds2 = sorted(list(set(y_proba2_val)), reverse=True)
        thresholds2 = [1.0] + thresholds2 + [0.0]
        
        best_recall = -1
        best_thresh = 0.5
        
        valid_thresholds = []
        
        for t in thresholds2:
            preds = (y_proba2_val >= t).astype(int)
            
            tp_s2 = y_val_s2[(y_val_s2 == 1) & (preds == 1)].count()
            fp_s2 = y_val_s2[(y_val_s2 == 0) & (preds == 1)].count()
            fn_s2 = y_val_s2[(y_val_s2 == 1) & (preds == 0)].count()
            tn_s2 = y_val_s2[(y_val_s2 == 0) & (preds == 0)].count()
            
            recall = tp_s2 / (tp_s2 + fn_s2) if (tp_s2 + fn_s2) > 0 else 0
            fpr = fp_s2 / (fp_s2 + tn_s2) if (fp_s2 + tn_s2) > 0 else 0
            
            if fpr <= 0.045:
                valid_thresholds.append((t, recall))
        
        if valid_thresholds:
            valid_thresholds.sort(key=lambda x: x[1], reverse=True)
            best_thresh = valid_thresholds[0][0]
            print(f"Constraint Met (FPR <= 4.5%). Max Recall: {valid_thresholds[0][1]:.4f}")
        else:
            print("Could not meet FPR <= 4.5%. Falling back to F1.")
            best_f1 = -1
            for t in thresholds2:
                preds = (y_proba2_val >= t).astype(int)
                tp = y_val_s2[(y_val_s2 == 1) & (preds == 1)].count()
                fp = y_val_s2[(y_val_s2 == 0) & (preds == 1)].count()
                fn = y_val_s2[(y_val_s2 == 1) & (preds == 0)].count()
                p = tp / (tp + fp) if (tp + fp) > 0 else 0
                r = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2*p*r/(p+r) if (p+r)>0 else 0
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = t
                    
        thresh2 = best_thresh
    else:
        print("Stage 1 filtered everything in Val. Stage 2 not needed for Val.")

    start_time = time.time()
    
    y_proba1_test = model1.predict_proba(X_test)[:, 1]
    stage1_flags = (y_proba1_test >= thresh1)
    
    final_preds = np.zeros(len(X_test), dtype=int)
    
    X_test_s2 = X_test[stage1_flags]
    
    if len(X_test_s2) > 0:
        y_proba2_test = model2.predict_proba(X_test_s2)[:, 1]
        stage2_flags = (y_proba2_test >= thresh2).astype(int)
        final_preds[stage1_flags] = stage2_flags
        
    inference_time = time.time() - start_time
    avg_inference_time_ms = (inference_time / len(X_test)) * 1000
    
    roc_auc = roc_auc_score(y_test, final_preds)
    
    precision = precision_score(y_test, final_preds)
    recall = recall_score(y_test, final_preds)
    f1 = f1_score(y_test, final_preds)
    f2 = fbeta_score(y_test, final_preds, beta=2)
    
    tn, fp, fn, tp = confusion_matrix(y_test, final_preds).ravel()
    
    money_saved = (tp * AVG_FRAUD_AMOUNT) - (fp * FP_COST)
    potential_loss = (fn * AVG_FRAUD_AMOUNT)
    
    print("\n" + "="*30)
    print("       RESULTS (TEST SET)       ")
    print("="*30)
    print(f"⏱️ Inference Speed: {avg_inference_time_ms:.4f} ms/sample (Total: {inference_time:.2f}s for {len(X_test)})")
    print(f"📉 ROC-AUC (Binary): {roc_auc:.4f}")
    print(f"🎯 Precision: {precision:.4f}")
    print(f"🔍 Recall:    {recall:.4f}")
    print(f"⚖️ F1-Score:  {f1:.4f}")
    print(f"⚖️ F2-Score:  {f2:.4f}")
    print("-" * 20)
    print(f"Confusion Matrix:\n TN={tn} | FP={fp}\n FN={fn} | TP={tp}")
    print("-" * 20)
    print(f"💰 Money Saved (Est.): ${money_saved:,.2f}")
    print(f"💸 Potential Loss (FN): ${potential_loss:,.2f}")
    print("="*30)
    
    explainer = shap.TreeExplainer(model2)
    
    if len(X_test_s2) > 0:
        sample_size = min(500, len(X_test_s2))
        X_shap = X_test_s2.sample(sample_size, random_state=42)
        shap_values = explainer.shap_values(X_shap)
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_shap, show=False)
        plt.title("SHAP Feature Importance (Stage 2 Model)")
        plt.tight_layout()
        plt.savefig(f'{PLOTS_DIR}/shap_summary.png')
        print(f"✅ SHAP summary saved to {PLOTS_DIR}/shap_summary.png")
    else:
        print("⚠️ No samples reached Stage 2 in Test, skipping SHAP.")

    model1.save_model(f'{MODELS_DIR}/fraud_model_stage1.cbm')
    model2.save_model(f'{MODELS_DIR}/fraud_model_stage2.cbm')
    with open(f'{MODELS_DIR}/thresholds.txt', 'w') as f:
        f.write(f"{thresh1}\n{thresh2}")
    
    print("\n💾 Models and thresholds saved.")

if __name__ == "__main__":
    train_and_evaluate()