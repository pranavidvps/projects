import pandas as pd
import os


DATA_PATH = "data/isl_landmarks.csv"


df = pd.read_csv(DATA_PATH)


print("\n" + "=" * 60)
print("SIGNBRIDGE DATASET INSPECTION")
print("=" * 60)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
for i, column in enumerate(df.columns):
    print(f"{i}: {column}")

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nPOSSIBLE LABEL COLUMNS:")

for column in df.columns:

    unique_values = df[column].nunique()

    if unique_values <= 50:
        print(
            f"{column}: "
            f"{unique_values} unique values"
        )

print("\nCLASS DISTRIBUTION CANDIDATES:")

for column in df.columns:

    unique_values = df[column].nunique()

    if 20 <= unique_values <= 40:
        print(f"\nCOLUMN: {column}")
        print(df[column].value_counts())

print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)