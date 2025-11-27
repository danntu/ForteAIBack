import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = 'data/merged_dataset.csv'

def analyze_direction():
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print("File not found.")
        return

    print(f"Total rows: {len(df)}")
    
    # Cardinality
    unique_directions = df['direction'].nunique()
    print(f"Unique Directions (Recipients): {unique_directions}")
    
    # Top recipients
    top_recipients = df['direction'].value_counts().head(10)
    print("\nTop 10 Recipients:")
    print(top_recipients)
    
    # Fraud per recipient
    fraud_df = df[df['target'] == 1]
    fraud_recipients = fraud_df['direction'].value_counts()
    print(f"\nRecipients involved in fraud: {len(fraud_recipients)}")
    print("Top Fraud Recipients:")
    print(fraud_recipients.head(5))
    
    # Overlap
    common_recipients = set(df[df['target']==0]['direction']) & set(df[df['target']==1]['direction'])
    print(f"\nRecipients with BOTH legit and fraud txns: {len(common_recipients)}")
    
    # Distribution of "Txns per Recipient"
    recipient_counts = df['direction'].value_counts()
    print("\nDistribution of Txns per Recipient:")
    print(recipient_counts.describe())

if __name__ == "__main__":
    analyze_direction()
