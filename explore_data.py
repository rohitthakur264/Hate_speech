"""Quick script to explore the archive dataset structure."""
import pandas as pd

train_path = r'c:\college\SEM 6\NLP lab\archive (1)\Dataset\Training\MultiLanguageTrainDataset.csv'
df = pd.read_csv(train_path)

print("TRAINING DATA")
print(f"  Shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")
print(f"  Labels: {sorted(df['label'].dropna().unique())}")
print(f"  Label dist: 0={int((df['label']==0).sum())}, 1={int((df['label']==1).sum())}, NaN={int(df['label'].isna().sum())}")
if 'language' in df.columns:
    print(f"  Languages: {sorted(df['language'].dropna().unique())}")
print(f"  Sample text[0]: {str(df['text'].iloc[0])[:80]}")
print(f"  Sample text[1]: {str(df['text'].iloc[1])[:80]}")

# Test
test_path = r'c:\college\SEM 6\NLP lab\archive (1)\Dataset\Testing\Test1\English_test.csv'
dt = pd.read_csv(test_path)
print(f"\nTEST DATA (English)")
print(f"  Shape: {dt.shape}")
print(f"  Columns: {dt.columns.tolist()}")
print(f"  Labels: {sorted(dt['label'].dropna().unique())}")
