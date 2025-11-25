import pandas as pd
import os

FILE_TRANS = 'data/транзакции_в_Мобильном_интернет_Банкинге.csv'
FILE_FEATS = 'data/поведенческие_паттерны_клиентов_3.csv'
OUTPUT_FILE = 'data/merged_dataset.csv'


def clean_currency_string(x):
    """В датасете много мусора и это часть кода превращает '1,24E+11' или '1,5' в float 1.24E+11 или 1.5, крч лучше делает, но нафиг дают такое я хз могли бы сразу норм датасет дать"""
    if pd.isna(x):
        return 0
    x = str(x).strip()
    x = x.replace(' ', '')
    x = x.replace(',', '.')
    x = x.replace("'", "")
    x = x.replace('"', "")
    try:
        return float(x)
    except:
        return 0


def read_csv_smart(filepath, row_header=1):
    """
    Умное чтение: перебирает кодировки (cp1251, utf-8) и разделители (;, ,)
    """
    encodings = ['cp1251', 'utf-8', 'latin1']
    separators = [';', ',']

    filename = os.path.basename(filepath)

    for enc in encodings:
        for sep in separators:
            try:
                print(f"{filename}: Пробую {enc} + '{sep}' ...")
                df_test = pd.read_csv(filepath, header=row_header, sep=sep, encoding=enc, nrows=2)
                if len(df_test.columns) < 2:
                    continue
                print(f"{filename}: Успех! Читаем весь файл...")
                df = pd.read_csv(filepath, header=row_header, sep=sep, encoding=enc)
                return df
            except UnicodeDecodeError:
                continue
            except Exception as e:
                continue

    print(f"Не удалось прочитать {filename} никаким способом!")
    return None


def load_and_clean_data():
    print("Загрузка данных ...")

    df_trans = read_csv_smart(FILE_TRANS, row_header=1)
    if df_trans is None: return

    df_trans.columns = df_trans.columns.str.strip()

    if 'transdate' in df_trans.columns:
        df_trans['transdate'] = df_trans['transdate'].astype(str).str.replace("'", "", regex=False)
        df_trans['transdate'] = pd.to_datetime(df_trans['transdate'], errors='coerce')
    else:
        print("❌ ОШИБКА: Не найдена колонка transdate в транзакциях!")
        return

    print(f"📊 Транзакции загружены: {df_trans.shape}")

    df_feats = read_csv_smart(FILE_FEATS, row_header=1)
    if df_feats is None: return

    df_feats.columns = df_feats.columns.str.strip()

    if 'transdate' in df_feats.columns:
        df_feats['transdate'] = df_feats['transdate'].astype(str).str.replace("'", "", regex=False)
        df_feats['transdate'] = pd.to_datetime(df_feats['transdate'], errors='coerce')
    else:
        print("❌ ОШИБКА: Не найдена колонка transdate в паттернах!")
        return

    # Список всех колонок, которые ДОЛЖНЫ быть числами, но могут быть текстом с запятыми потому что организаторы гондоны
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

    print("🧹 Чистим числа в паттернах...")
    for col in numeric_cols:
        if col in df_feats.columns:
            df_feats[col] = df_feats[col].apply(clean_currency_string)
            df_feats[col] = df_feats[col].fillna(0)

    print(f"📊 Паттерны загружены: {df_feats.shape}")

    print("Объединяем таблицы...")
    df_trans = df_trans.dropna(subset=['transdate'])
    df_feats = df_feats.dropna(subset=['transdate'])

    df_full = pd.merge(
        df_trans,
        df_feats,
        on=['cst_dim_id', 'transdate'],
        how='left'
    )

    target_col = [c for c in df_full.columns if 'target' in c.lower()]
    if target_col:
        t_col = target_col[0]
        df_full[t_col] = pd.to_numeric(df_full[t_col], errors='coerce').fillna(0).astype(int)
        if t_col != 'target':
            df_full.rename(columns={t_col: 'target'}, inplace=True)

    if 'amount' in df_full.columns:
        df_full['amount'] = df_full['amount'].apply(clean_currency_string)

    print(f"ГОТОВО! Итоговый размер: {df_full.shape}")
    df_full.to_csv(OUTPUT_FILE, index=False)
    print(f"Файл сохранен: {OUTPUT_FILE}")

    return df_full


if __name__ == "__main__":
    if os.path.exists(FILE_TRANS) and os.path.exists(FILE_FEATS):
        load_and_clean_data()
    else:
        print("❌ Файлы не найдены.")