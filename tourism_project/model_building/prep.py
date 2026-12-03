
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/tourism.csv")
ARTIFACT_DIR = Path("model_building/artifacts")
TARGET = "ProdTaken"

# Customer attributes available before the first marketing contact.
# Interaction fields and identifiers are intentionally excluded to avoid leakage.
FEATURE_COLUMNS = [
    "Age", "CityTier", "Occupation", "Gender",
    "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting",
    "Designation", "MonthlyIncome"
]


def prepare_data():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET]
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    # Remove exact duplicate records if any are introduced in a future data refresh.
    rows_before = len(df)
    df = df.drop_duplicates().copy()
    print(f"Removed {rows_before - len(df)} duplicate row(s).")

    # A missing target cannot be used for supervised learning; remove only those rows.
    missing_target = int(df[TARGET].isna().sum())
    if missing_target:
        print(f"Removing {missing_target} row(s) with missing target values.")
        df = df.dropna(subset=[TARGET]).copy()

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("ProdTaken must contain only binary values 0 and 1.")

    # Standardize known inconsistent category labels.
    df["Gender"] = df["Gender"].astype("string").str.strip().replace({"Fe Male": "Female"})
    df["MaritalStatus"] = (
        df["MaritalStatus"].astype("string").str.strip().replace({"Unmarried": "Single"})
    )

    # Feature engineering: estimate accompanying adults.
    df["AdultsVisiting"] = (
        pd.to_numeric(df["NumberOfPersonVisiting"], errors="coerce")
        - pd.to_numeric(df["NumberOfChildrenVisiting"], errors="coerce")
    ).clip(lower=0)

    features = FEATURE_COLUMNS + ["AdultsVisiting"]
    # Select only modelling features and the target. CustomerID, Unnamed: 0,
    # ProductPitched and sales-interaction fields are intentionally excluded.
    cleaned_data = df[features + [TARGET]].copy()
    X = cleaned_data[features].copy()
    y = cleaned_data[TARGET].astype(int).copy()

    # Stratification preserves the minority purchase class in both partitions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_data.to_csv(ARTIFACT_DIR / "cleaned_tourism_data.csv", index=False)
    X_train.to_csv(ARTIFACT_DIR / "Xtrain.csv", index=False)
    X_test.to_csv(ARTIFACT_DIR / "Xtest.csv", index=False)
    y_train.to_frame(name=TARGET).to_csv(ARTIFACT_DIR / "ytrain.csv", index=False)
    y_test.to_frame(name=TARGET).to_csv(ARTIFACT_DIR / "ytest.csv", index=False)

    print("DATA PREPARATION: COMPLETED")
    print(f"Cleaned modelling dataset shape: {cleaned_data.shape}")
    print(f"Training feature shape: {X_train.shape} | Testing feature shape: {X_test.shape}")
    print(f"Training target shape: {y_train.shape} | Testing target shape: {y_test.shape}")
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")
    print(f"Training purchase rate: {y_train.mean():.3f}")
    print(f"Testing purchase rate: {y_test.mean():.3f}")
    print("Saved train/test splits to:", ARTIFACT_DIR)
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    prepare_data()
