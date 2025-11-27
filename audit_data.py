import json
import os
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from train_model import prepare_features, build_feature_matrix

DATA_PATH = "data/merged_dataset.csv"
BUSINESS_KPIS_FILE = "models/business_kpis.json"


def audit_data():
    print("Старт детального аудита полного датасета...")
    try:
        df_raw = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(
            "Файл merged_dataset.csv не найден. Сначала выполните data_prep.py для подготовки данных."
        )
        return

    df = prepare_features(df_raw)
    total_rows = len(df)
    print(f"Всего строк в датасете: {total_rows}")
    print("\n--- 1. Баланс целевого признака (Target) ---")
    target_counts = df["target"].value_counts()
    print(target_counts)
    fraud_rate = (target_counts.get(1, 0) / total_rows) * 100
    print(f"Доля мошеннических транзакций: {fraud_rate:.4f}%")
    if fraud_rate < 0.1:
        print("Редкий фрод: целесообразно использовать балансировку классов.")
    print("\n--- 2. Проверка полноты поведенческих фич ---")
    if "logins_last_30_days" in df.columns:
        empty_behavior = df[df["logins_last_30_days"] == 0].shape[0]
        miss_rate = (empty_behavior / total_rows) * 100
        print(
            f"Строк без истории логинов за 30 дней: {empty_behavior} ({miss_rate:.2f}%)"
        )
    else:
        print("Колонка logins_last_30_days отсутствует.")
    print("\n--- 3. Корреляции числовых признаков с Target ---")
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()["target"].sort_values(ascending=False)
    print("Топ-10 признаков по корреляции с фродом:")
    print(correlations.head(10))
    print("\nТоп-5 наименее коррелирующих признаков:")
    print(correlations.tail(5))
    high_corr = correlations[abs(correlations) > 0.85].drop("target", errors="ignore")
    if not high_corr.empty:
        print(
            f"Найдены признаки с сильной корреляцией с target (>|0.85|): {high_corr.index.tolist()}"
        )
    else:
        print("Сильно коррелирующих с target признаков не обнаружено.")
    dupes = df.duplicated().sum()
    if dupes > 0:
        print(f"\nНайдено {dupes} полностью дублирующих строк.")
    else:
        print("\nПолные дубликаты отсутствуют.")
    print("\n--- 4. Оценка каскада Strict Blocking (2-Stage) ---")
    try:
        with open("models/thresholds.txt", "r") as f:
            lines = f.readlines()
            thresh1 = float(lines[0].strip())
            thresh2 = float(lines[1].strip())
        print(f"Порог Stage1={thresh1:.6f}, Stage2={thresh2:.6f}")
        model1 = CatBoostClassifier()
        model1.load_model("models/fraud_model_stage1.cbm")
        model2 = CatBoostClassifier()
        model2.load_model("models/fraud_model_stage2.cbm")

        X, _, feature_cols, _ = build_feature_matrix(df)
        y_true = df["target"].astype(int).values

        y_proba1 = model1.predict_proba(X)[:, 1]
        stage1_flags = y_proba1 >= thresh1
        print(f"Stage 1 пометил {int(stage1_flags.sum())} транзакций.")
        final_decision = np.zeros(len(df), dtype=int)
        if stage1_flags.sum() > 0:
            X_stage2 = X[stage1_flags]
            y_proba2 = model2.predict_proba(X_stage2)[:, 1]
            stage2_flags = (y_proba2 >= thresh2).astype(int)
            final_decision[stage1_flags] = stage2_flags

        df["final_decision"] = final_decision

        total_fraud = int(df["target"].sum())
        caught_fraud = df[(df["target"] == 1) & (df["final_decision"] == 1)].shape[0]
        total_legit = len(df) - total_fraud
        blocked_legit = df[(df["target"] == 0) & (df["final_decision"] == 1)].shape[0]

        recall_cascade = caught_fraud / total_fraud * 100 if total_fraud > 0 else 0.0
        fpr_cascade = blocked_legit / total_legit * 100 if total_legit > 0 else 0.0
        print("Итог по каскаду:")
        if total_fraud > 0:
            print(
                f"   Обнаружено мошеннических транзакций: {caught_fraud} из {total_fraud} ({recall_cascade:.2f}%)"
            )
        print(
            f"   Заблокировано легитимных транзакций: {blocked_legit} из {total_legit} ({fpr_cascade:.2f}%)"
        )
        print("\nСохранение классифицированных пользовательских ID...")
        fraud_ids = (
            df[df["final_decision"] == 1]["cst_dim_id"].dropna().astype(int).unique()
        )
        safe_ids = (
            df[df["final_decision"] == 0]["cst_dim_id"].dropna().astype(int).unique()
        )
        with open("classified_ids.txt", "w") as f:
            f.write(f"--- DETECTED FRAUDSTERS ({len(fraud_ids)}) ---\n")
            for uid in fraud_ids:
                f.write(f"{uid}\n")
            f.write(f"\n--- SAFE USERS ({len(safe_ids)}) ---\n")
            for uid in safe_ids:
                f.write(f"{uid}\n")
        print("Файл classified_ids.txt сохранен.")
        print("\n--- 5. Денежный эффект и бизнес-KPI ---")
        total_fraud_amount = float(
            df.loc[df["target"] == 1, "amount"].fillna(0).sum()
        )
        total_legit_amount = float(
            df.loc[df["target"] == 0, "amount"].fillna(0).sum()
        )
        caught_fraud_amount = float(
            df[(df["target"] == 1) & (df["final_decision"] == 1)]["amount"]
            .fillna(0)
            .sum()
        )
        blocked_legit_amount = float(
            df[(df["target"] == 0) & (df["final_decision"] == 1)]["amount"]
            .fillna(0)
            .sum()
        )

        print(
            f"Суммарный объём мошеннических переводов в данных: {total_fraud_amount:,.2f}"
        )
        print(
            f"Сумма потенциального предотвращенного ущерба (касCADE): {caught_fraud_amount:,.2f}"
        )
        print(
            f"Объём легитимных средств, попавших под блокировку: {blocked_legit_amount:,.2f}"
        )

        baseline_metrics_path = "models/metrics.json"
        baseline_info = None
        if os.path.exists(baseline_metrics_path):
            with open(baseline_metrics_path, "r") as f:
                metrics_obj = json.load(f)
            baseline_info = metrics_obj.get("baseline")

        baseline_decision = None
        baseline_caught = baseline_blocked = 0
        baseline_caught_amount = baseline_blocked_amount = 0.0

        if baseline_info is not None and "amount_threshold" in baseline_info:
            thr = baseline_info["amount_threshold"]
            baseline_decision = (df["amount"].fillna(0) >= thr).astype(int).values
            baseline_caught = int(
                ((df["target"].values == 1) & (baseline_decision == 1)).sum()
            )
            baseline_blocked = int(
                ((df["target"].values == 0) & (baseline_decision == 1)).sum()
            )
            baseline_caught_amount = float(
                df[(df["target"] == 1) & (baseline_decision == 1)]["amount"]
                .fillna(0)
                .sum()
            )
            baseline_blocked_amount = float(
                df[(df["target"] == 0) & (baseline_decision == 1)]["amount"]
                .fillna(0)
                .sum()
            )
            print(
                f"\nBaseline по сумме amount >= {thr:.2f}: поймано фрода {baseline_caught}, заблокировано легита {baseline_blocked}"
            )
            print(
                f"Сумма предотвращенного ущерба baseline: {baseline_caught_amount:,.2f}"
            )
            print(
                f"Объём легитимных средств под блокировкой baseline: {baseline_blocked_amount:,.2f}"
            )

        extra_prevented = (
            caught_fraud_amount - baseline_caught_amount
            if baseline_info is not None
            else 0.0
        )
        fewer_legit_blocked = (
            baseline_blocked_amount - blocked_legit_amount
            if baseline_info is not None
            else 0.0
        )

        business_kpis = {
            "dataset": {
                "total_rows": int(total_rows),
                "total_fraud_transactions": int(total_fraud),
                "total_legit_transactions": int(total_legit),
                "fraud_rate_percent": float(fraud_rate),
                "total_fraud_amount": float(total_fraud_amount),
                "total_legit_amount": float(total_legit_amount),
            },
            "cascade": {
                "caught_fraud_transactions": int(caught_fraud),
                "caught_fraud_amount": float(caught_fraud_amount),
                "blocked_legit_transactions": int(blocked_legit),
                "blocked_legit_amount": float(blocked_legit_amount),
                "recall_percent": float(recall_cascade),
                "false_positive_rate_percent": float(fpr_cascade),
            },
            "baseline": {
                "enabled": baseline_info is not None,
                "amount_threshold": float(
                    baseline_info["amount_threshold"]
                )
                if baseline_info is not None
                else None,
                "caught_fraud_transactions": int(baseline_caught),
                "caught_fraud_amount": float(baseline_caught_amount),
                "blocked_legit_transactions": int(baseline_blocked),
                "blocked_legit_amount": float(baseline_blocked_amount),
            },
            "business_impact": {
                "extra_prevented_amount_vs_baseline": float(extra_prevented),
                "fewer_legit_blocked_amount_vs_baseline": float(
                    fewer_legit_blocked
                ),
            },
        }

        os.makedirs(os.path.dirname(BUSINESS_KPIS_FILE), exist_ok=True)
        with open(BUSINESS_KPIS_FILE, "w") as f:
            json.dump(business_kpis, f, indent=2, ensure_ascii=False)
        print("\nJSON с бизнес-KPI сохранен в models/business_kpis.json.")
    except Exception as e:
        print(f"Ошибка при аудите: {e}")


if __name__ == "__main__":
    audit_data()
