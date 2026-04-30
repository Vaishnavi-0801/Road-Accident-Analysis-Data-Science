import pandas as pd

# Load dataset
df = pd.read_csv('c:/DV_CP/DATA/indian_roads_dataset.csv')

# Analysis
info = {
    "Total Records": len(df),
    "Total Columns": len(df.columns),
    "Numerical Features": df.select_dtypes(include=['int64', 'float64']).columns.tolist(),
    "Categorical Features": df.select_dtypes(include=['object']).columns.tolist(),
    "Missing Values": df.isnull().sum().to_dict()
}

print("--- PHASE 1: DATASET ANALYSIS REPORT ---")
print(f"Total Records: {info['Total Records']}")
print(f"Total Columns: {info['Total Columns']}")
print("\nNumerical Features:")
for col in info['Numerical Features']:
    print(f" - {col}")

print("\nCategorical Features:")
for col in info['Categorical Features']:
    print(f" - {col}")

print("\nMissing Values Check:")
for col, val in info['Missing Values'].items():
    if val > 0:
        print(f" - {col}: {val} missing values")

print("\nDataset Summary:")
print(df.describe(include='all').iloc[0:3, :]) # Top summary stats
