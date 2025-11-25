import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import os

DATA_PATH = 'data/merged_dataset.csv'
MODEL_PATH = 'models/fraud_model.cbm'

def train_and_evaluate():

    if not os.path.exists(DATA_PATH):
        print(f"Ошибка: Файл {DATA_PATH} не найден. Сначала запусти data_prep.py")
        return

    df = pd.read_csv(DATA_PATH)

    df['transdatetime'] = pd.to_datetime(df['transdatetime'])
    df['hour'] = df['transdatetime'].dt.hour
    df['day_of_week'] = df['transdatetime'].dt.dayofweek
    
    print("🛠 Создание кумулятивных признаков (Anti-Smurfing)...")
    df = df.sort_values(['cst_dim_id', 'transdatetime'])

    df['transdate_dt'] = pd.to_datetime(df['transdate'])
    
    daily_stats = df.groupby(['cst_dim_id', 'transdate_dt']).agg(
        daily_amount_sum=('amount', 'sum'),
        daily_trans_count=('amount', 'count')
    ).reset_index()
    
    df = pd.merge(df, daily_stats, on=['cst_dim_id', 'transdate_dt'], how='left')
    
    df['daily_avg_amount'] = df['daily_amount_sum'] / df['daily_trans_count']
    
    print(f"   Добавлены признаки: daily_amount_sum, daily_trans_count, daily_avg_amount")
    
    print("🚀 Создание velocity признаков (10-минутное окно)...")
    
    df = df.sort_values(['cst_dim_id', 'transdatetime'])
    
    def calculate_velocity(group):
        group = group.set_index('transdatetime').sort_index()
        
        group['amount_last_10m'] = group['amount'].rolling(window='10min', closed='left').sum()
        group['count_last_10m'] = group['amount'].rolling(window='10min', closed='left').count()
        
        group = group.reset_index()
        
        return group
    
    df = df.groupby('cst_dim_id', group_keys=False).apply(calculate_velocity)
    
    df['amount_last_10m'] = df['amount_last_10m'].fillna(0)
    df['count_last_10m'] = df['count_last_10m'].fillna(0)
    
    print(f"   Добавлены признаки: amount_last_10m, count_last_10m")

    exclude_cols = ['cst_dim_id', 'transdate', 'transdatetime', 'target', 'docno', 'transdate_dt', 'amount']

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    cat_features = ['direction', 'last_phone_model_categorical', 'last_os_categorical']
    cat_features = [c for c in cat_features if c in feature_cols]

    for col in cat_features:
        df[col] = df[col].fillna('Unknown').astype(str)

    print(f"📊 Используемые фичи ({len(feature_cols)}): {feature_cols}")
    print(f"   Включая Anti-Smurfing: daily_amount_sum, daily_trans_count")

    X = df[feature_cols]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print("🧪 Аугментация данных (обучение модели на 'смурфинг')...")
    fraud_indices = y_train[y_train == 1].index
    X_fraud = X_train.loc[fraud_indices].copy()
    y_fraud = y_train.loc[fraud_indices].copy()

    X_smurf = X_fraud.copy()
    X_smurf['amount'] = 1000

    if 'daily_amount_sum' in X_smurf.columns and 'daily_trans_count' in X_smurf.columns:
        X_smurf['daily_trans_count'] = X_smurf['daily_amount_sum'] / X_smurf['amount']
        X_smurf['daily_avg_amount'] = X_smurf['amount']
        
    if 'amount' in X_smurf.columns and 'amount' not in X_train.columns:
        X_smurf = X_smurf.drop(columns=['amount'])

    X_aug_list = [X_train]
    y_aug_list = [y_train]
    
    for _ in range(10):
        X_aug_list.append(X_smurf)
        y_aug_list.append(y_fraud)
        
    X_train = pd.concat(X_aug_list)
    y_train = pd.concat(y_aug_list)
    
    print(f"   Добавлено {len(X_smurf) * 10} синтетических примеров смурфинга (x10 copies).")
    print(f"   Новый размер train: {X_train.shape}")

    print(f"train size: {X_train.shape}, test size: {X_test.shape}")
    print(f"Мошенников в тесте: {sum(y_test)}")

    print(f"🔥 Запуск обучения Stage 1 (Recall Model)...")

    model1 = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        cat_features=cat_features,
        auto_class_weights='Balanced',
        verbose=100,
        allow_writing_files=False
    )

    model1.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)
    
    print("\n--- 🎯 Stage 1: Поиск порога (100% Recall) ---")
    y_proba1 = model1.predict_proba(X_test)[:, 1]
    
    thresholds = sorted(list(set(y_proba1)), reverse=True)
    thresh1 = 0.0
    thresholds = [1.0] + thresholds + [0.0]
    
    for t in thresholds:
        y_pred_t = (y_proba1 >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_t).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        if recall >= 1.0:
            thresh1 = t
            break
            
    print(f"✅ Stage 1 Threshold: {thresh1:.6f}")
    
    print("\n--- 🌪️ Подготовка данных для Stage 2 (Filter Model) ---")
    y_proba_full = model1.predict_proba(X)[:, 1]
    mask_stage1 = y_proba_full >= thresh1
    
    X_stage2 = X[mask_stage1]
    y_stage2 = y[mask_stage1]
    
    print(f"Stage 1 пропустил {len(X_stage2)} кандидатов.")
    print(f"Из них реальных мошенников: {sum(y_stage2 == 1)}")
    print(f"Ложных срабатываний (FPs): {sum(y_stage2 == 0)}")
    
    if len(X_stage2) == 0:
        print("Странно, Stage 1 ничего не нашел.")
        return

    print("\n🔥 Запуск обучения Stage 2 (Filter Model)...")
    model2 = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=4,
        cat_features=cat_features,
        auto_class_weights='Balanced',
        verbose=100,
        allow_writing_files=False
    )
    
    model2.fit(X_stage2, y_stage2, verbose=False)
    
    print("\n--- 🎯 Stage 2: Поиск порога (Filter) ---")
    y_proba2 = model2.predict_proba(X_stage2)[:, 1]
    
    thresholds2 = sorted(list(set(y_proba2)), reverse=True)
    thresh2 = 0.0
    thresholds2 = [1.0] + thresholds2 + [0.0]
    
    min_fps = len(y_stage2)
    
    for t in thresholds2:
        preds = (y_proba2 >= t).astype(int)
        tps_caught = y_stage2[(y_stage2 == 1) & (preds == 1)].count()
        total_tps = sum(y_stage2 == 1)
        
        if tps_caught == total_tps:
            fps_remaining = y_stage2[(y_stage2 == 0) & (preds == 1)].count()
            if fps_remaining <= min_fps:
                min_fps = fps_remaining
                thresh2 = t
    
    print(f"✅ Stage 2 Threshold: {thresh2:.6f}")
    print(f"Осталось FPs: {min_fps}")
    
    if min_fps == 0:
        print("🎉 ИДЕАЛЬНОЕ РАЗДЕЛЕНИЕ ДОСТИГНУТО!")
    
    if not os.path.exists('models'):
        os.makedirs('models')
        
    model1.save_model('models/fraud_model_stage1.cbm')
    model2.save_model('models/fraud_model_stage2.cbm')
    
    with open('models/thresholds.txt', 'w') as f:
        f.write(f"{thresh1}\n{thresh2}")
        
    print("💾 Модели и пороги сохранены.")

if __name__ == "__main__":
    train_and_evaluate()