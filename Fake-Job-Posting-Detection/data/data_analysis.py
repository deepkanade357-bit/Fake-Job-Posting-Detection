import pandas as pd

# Load the dataset
df = pd.read_csv("data/fake_job_postings.csv")

# Show basic information
print("========== DATASET INFORMATION ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== FAKE vs GENUINE ==========")
print(df["fraudulent"].value_counts())