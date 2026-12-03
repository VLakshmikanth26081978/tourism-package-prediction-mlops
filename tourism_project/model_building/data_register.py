
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/tourism.csv")

EXPECTED_COLUMNS = [
    "Unnamed: 0", "CustomerID", "ProdTaken", "Age", "TypeofContact",
    "CityTier", "DurationOfPitch", "Occupation", "Gender",
    "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
    "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"
]

def register_dataset():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_PATH}. Add tourism.csv to the data folder.")

    df = pd.read_csv(RAW_PATH)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    unexpected_columns = sorted(set(df.columns) - set(EXPECTED_COLUMNS))

    if missing_columns:
        raise ValueError(f"Dataset schema validation failed. Missing columns: {missing_columns}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if "ProdTaken" not in df.columns:
        raise ValueError("Target column ProdTaken is missing.")
    if not set(df["ProdTaken"].dropna().unique()).issubset({0, 1}):
        raise ValueError("ProdTaken must contain only binary values 0 and 1.")

    print("DATASET REGISTRATION: PASSED")
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("Missing values by column:")
    print(df.isna().sum().to_string())
    print("Target distribution:")
    print(df["ProdTaken"].value_counts(dropna=False).sort_index().to_string())
    if unexpected_columns:
        print(f"Note - unexpected columns detected: {unexpected_columns}")
    print("Validated columns:", ", ".join(df.columns))
    return df

if __name__ == "__main__":
    register_dataset()
