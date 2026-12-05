"""Prepare, validate, sample, split, and preprocess the Steam dataset."""

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Relative paths from project3_pytorch/ root
RAW_DATA_PATH = Path("data/steam.csv")
CLEANED_DATA_PATH = Path("data/cleaned_games.csv")
REJECTED_DATA_PATH = Path("data/rejected_rows.csv")
SPLITS_DIR = Path("data/splits")
PREPROCESS_PATH = Path("artifacts/preprocess.json")

CLASSES = ["Low", "Medium", "High"]
NUMERIC_FEATURES = [
    "price",
    "achievements",
    "required_age",
    "release_year",
    "release_month",
]
LOG_FEATURES = ["price", "achievements"]
VALID_AGES = [0, 3, 7, 12, 16, 18]
LEAKAGE_COLUMNS = [
    "positive_ratings",
    "negative_ratings",
    "average_playtime",
    "median_playtime",
    "steamspy_tags",
    "developer",
    "publisher",
    "english",
    "name",
    "appid",
]
SAMPLE_SIZE = 1500
RANDOM_STATE = 42


# Split a ";"-separated string into exact, non-empty items.
def split_semicolon_items(value):
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


# Parse a "YYYY-MM-DD" release date string into (year, month), or return None if invalid.
def parse_release_date(value):
    if pd.isna(value):
        return None
    try:
        dt = datetime.strptime(str(value).strip(), "%Y-%m-%d")
        return dt.year, dt.month
    except ValueError:
        return None


# Parse an owners range like "20000-50000" and map lower bound to (tier_name, tier_idx).
def parse_owners_tier(value):
    if pd.isna(value):
        return None
    parts = str(value).strip().split("-")
    if len(parts) != 2:
        return None
    try:
        lower = int(parts[0].strip())
        upper = int(parts[1].strip())
    except ValueError:
        return None
    if lower < 0 or upper < lower:
        return None
    if lower == 0:
        return "Low", 0
    if 20000 <= lower < 100000:
        return "Medium", 1
    if lower >= 100000:
        return "High", 2
    return None


# Parse a non-negative finite number, or return None if invalid.
def parse_non_negative_float(value):
    if pd.isna(value):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num) or num < 0:
        return None
    return num


# Validate every row and separate valid records from rejected records with reasons.
def validate_rows(df):
    valid_records = []
    rejected_records = []

    for _, row in df.iterrows():
        reasons = []

        parsed_date = parse_release_date(row.get("release_date"))
        if parsed_date is None:
            reasons.append("unparsable release_date")

        price = parse_non_negative_float(row.get("price"))
        if price is None:
            reasons.append("invalid or negative price")

        achievements = parse_non_negative_float(row.get("achievements"))
        if achievements is None:
            reasons.append("invalid or negative achievements")

        required_age = parse_non_negative_float(row.get("required_age"))
        if required_age is None:
            reasons.append("invalid required_age")

        tier_info = parse_owners_tier(row.get("owners"))
        if tier_info is None:
            reasons.append("unparsable owners")

        platforms = split_semicolon_items(row.get("platforms"))
        if not platforms:
            reasons.append("empty platforms")

        genres = split_semicolon_items(row.get("genres"))
        if not genres:
            reasons.append("empty genres")

        if reasons:
            bad_row = row.to_dict()
            bad_row["reason"] = "; ".join(reasons)
            rejected_records.append(bad_row)
            continue

        record = row.to_dict()
        record["release_year"] = parsed_date[0]
        record["release_month"] = parsed_date[1]
        record["price"] = price
        record["achievements"] = achievements
        record["required_age"] = required_age
        record["tier"] = tier_info[0]
        record["tier_idx"] = tier_info[1]
        valid_records.append(record)

    valid_df = pd.DataFrame(valid_records)
    rejected_columns = list(df.columns) + ["reason"]
    rejected_df = pd.DataFrame(rejected_records, columns=rejected_columns)
    return valid_df, rejected_df


# Fit top-12 genres, numeric means/stds, and year bounds on the TRAIN split only.
def fit_preprocessor(train_df):
    genre_counter = Counter()
    for genres_str in train_df["genres"]:
        for genre in split_semicolon_items(genres_str):
            genre_counter[genre] += 1

    # Take the 12 most frequent genres from the training set.
    top_genres = [genre for genre, _ in genre_counter.most_common(12)]

    # Build raw numeric matrix and apply log1p to price and achievements first.
    numeric_raw = train_df[NUMERIC_FEATURES].to_numpy(dtype=np.float64).copy()
    numeric_raw[:, 0] = np.log1p(numeric_raw[:, 0])
    numeric_raw[:, 1] = np.log1p(numeric_raw[:, 1])

    mean = numeric_raw.mean(axis=0)
    std = numeric_raw.std(axis=0)
    # Prevent division by zero if any numeric feature is constant in train.
    std = np.where(std == 0, 1.0, std)

    feature_order = (
        list(NUMERIC_FEATURES)
        + ["platform_windows", "platform_mac", "platform_linux"]
        + ["cat_single_player", "cat_multi_player"]
        + [f"genre_{g}" for g in top_genres]
    )

    return {
        "classes": CLASSES,
        "feature_order": feature_order,
        "numeric_features": list(NUMERIC_FEATURES),
        "log_features": list(LOG_FEATURES),
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "genres": top_genres,
        "year_min": int(train_df["release_year"].min()),
        "year_max": int(train_df["release_year"].max()),
        "valid_ages": list(VALID_AGES),
    }


# Transform a DataFrame split into (X float32, y int64) using the fitted preprocessor.
def transform_split(df, preprocess):
    mean = np.array(preprocess["mean"], dtype=np.float64)
    std = np.array(preprocess["std"], dtype=np.float64)
    top_genres = preprocess["genres"]

    # 1-5: Numeric features with log1p on price and achievements, then standardization.
    numeric = df[NUMERIC_FEATURES].to_numpy(dtype=np.float64).copy()
    numeric[:, 0] = np.log1p(numeric[:, 0])
    numeric[:, 1] = np.log1p(numeric[:, 1])
    numeric = (numeric - mean) / std

    rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        platforms = set(split_semicolon_items(row["platforms"]))
        categories = set(split_semicolon_items(row["categories"]))
        genres = set(split_semicolon_items(row["genres"]))

        # 6-8: Binary platform indicators (exact match).
        plat_flags = [
            1.0 if "windows" in platforms else 0.0,
            1.0 if "mac" in platforms else 0.0,
            1.0 if "linux" in platforms else 0.0,
        ]
        # 9-10: Binary category indicators (exact match).
        cat_flags = [
            1.0 if "Single-player" in categories else 0.0,
            1.0 if "Multi-player" in categories else 0.0,
        ]
        # 11-22: Multi-hot indicators for the top-12 training genres (exact match).
        genre_flags = [1.0 if g in genres else 0.0 for g in top_genres]

        feature_row = list(numeric[idx]) + plat_flags + cat_flags + genre_flags
        rows.append(feature_row)

    X = np.array(rows, dtype=np.float32)
    y = df["tier_idx"].to_numpy(dtype=np.int64)
    return X, y


# Count samples per class index in a split for clear reporting.
def get_class_counts(y):
    return {name: int((y == idx).sum()) for idx, name in enumerate(CLASSES)}


# Run the full data validation, sampling, splitting, and preprocessing pipeline.
def main():
    raw_df = pd.read_csv(RAW_DATA_PATH)
    rows_read = len(raw_df)

    # Drop duplicate appid rows while keeping the first occurrence.
    dedup_df = raw_df.drop_duplicates(subset=["appid"], keep="first").reset_index(drop=True)

    # Validate all rows and save rejected rows (always overwriting).
    valid_df, rejected_df = validate_rows(dedup_df)
    REJECTED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    rejected_df.to_csv(REJECTED_DATA_PATH, index=False)

    # Take a stratified random sample of exactly 1,500 rows (course constraint).
    sampled_df, _ = train_test_split(
        valid_df,
        train_size=SAMPLE_SIZE,
        stratify=valid_df["tier"],
        random_state=RANDOM_STATE,
    )
    sampled_df = sampled_df.reset_index(drop=True)

    # Save the 1,500 sampled rows cleanly (drop helper columns derived only for splitting).
    raw_columns = list(raw_df.columns)
    sampled_df[raw_columns].to_csv(CLEANED_DATA_PATH, index=False)

    # Split the 1,500 rows FIRST into 70% train (1050), 15% val (225), 15% test (225).
    train_df, temp_df = train_test_split(
        sampled_df,
        train_size=0.70,
        stratify=sampled_df["tier_idx"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["tier_idx"],
        random_state=RANDOM_STATE,
    )

    # Fit preprocessing strictly on the training split to prevent data leakage.
    preprocess = fit_preprocessor(train_df)
    PREPROCESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREPROCESS_PATH.open("w", encoding="utf-8") as f:
        json.dump(preprocess, f, indent=2)

    # Transform and save each split as compressed/uncompressed .npz arrays.
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = transform_split(train_df, preprocess)
    X_val, y_val = transform_split(val_df, preprocess)
    X_test, y_test = transform_split(test_df, preprocess)

    np.savez(SPLITS_DIR / "train.npz", X=X_train, y=y_train)
    np.savez(SPLITS_DIR / "val.npz", X=X_val, y=y_val)
    np.savez(SPLITS_DIR / "test.npz", X=X_test, y=y_test)

    # Print summary statistics required for verification.
    print(f"Rows read: {rows_read}")
    print(f"Rows rejected: {len(rejected_df)}")
    print(f"Rows sampled: {len(sampled_df)}")
    print(f"Train size: {len(y_train)}, class counts: {get_class_counts(y_train)}")
    print(f"Val size: {len(y_val)}, class counts: {get_class_counts(y_val)}")
    print(f"Test size: {len(y_test)}, class counts: {get_class_counts(y_test)}")
    print(f"Top 12 genres (train): {preprocess['genres']}")
    print(f"Train year_min: {preprocess['year_min']}, year_max: {preprocess['year_max']}")
    print(f"Feature count: {len(preprocess['feature_order'])}")
    print(f"Excluded leakage columns: {LEAKAGE_COLUMNS}")


if __name__ == "__main__":
    main()
