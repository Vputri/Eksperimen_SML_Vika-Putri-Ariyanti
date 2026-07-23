"""
automate_Vika-Putri-Ariyanti.py
================================
Otomatisasi preprocessing dataset Telco Customer Churn.

Berisi konversi langkah-langkah dari notebook eksperimen
(Eksperimen_Vika-Putri-Ariyanti.ipynb) menjadi fungsi yang dapat dipanggil
ulang sehingga mengembalikan data yang siap dilatih.

Pemakaian CLI:
    python automate_Vika-Putri-Ariyanti.py \
        --input ../telco_raw.csv \
        --output telco_preprocessing

Pemakaian sebagai modul:
    from automate_Vika_Putri_Ariyanti import preprocess_data
    X_train, X_test, y_train, y_test = preprocess_data("telco_raw.csv", "telco_preprocessing")
"""

from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET_COL = "Churn"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
DROP_COLS = ["customerID"]


def load_data(input_path: str) -> pd.DataFrame:
    """Load dataset mentah dari CSV."""
    df = pd.read_csv(input_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Bersihkan data: buang kolom id, perbaiki TotalCharges, hapus duplikat."""
    df = df.copy()

    # Buang kolom identifier yang tidak informatif.
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # TotalCharges terbaca sebagai object karena ada 11 baris berisi spasi kosong.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Imputasi nilai kosong TotalCharges dengan median (pelanggan tenure 0).
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Hapus duplikat bila ada.
    df = df.drop_duplicates().reset_index(drop=True)

    return df


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Encoding fitur kategorikal (one-hot) dan target (biner)."""
    df = df.copy()

    # Target: Yes/No -> 1/0
    y = (df[TARGET_COL].map({"Yes": 1, "No": 0})).astype(int)
    df = df.drop(columns=[TARGET_COL])

    # SeniorCitizen sudah 0/1; sisanya kolom object -> one-hot encoding.
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # Pastikan seluruh kolom bertipe numerik.
    df = df.astype(float)

    return df, y


def scale_split(
    X: pd.DataFrame, y: pd.Series, output_dir: str, test_size: float = 0.2
):
    """Split stratified train/test lalu scaling fitur numerik (fit di train saja)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    numeric_present = [c for c in NUMERIC_COLS if c in X_train.columns]

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[numeric_present] = scaler.fit_transform(X_train[numeric_present])
    X_test[numeric_present] = scaler.transform(X_test[numeric_present])

    # Simpan scaler dan daftar kolom agar preprocessing konsisten saat inference.
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    with open(os.path.join(output_dir, "feature_columns.json"), "w") as f:
        json.dump(list(X_train.columns), f, indent=2)

    return X_train, X_test, y_train, y_test


def preprocess_data(
    input_path: str,
    output_dir: str = "telco_preprocessing",
    test_size: float = 0.2,
):
    """Pipeline penuh: load -> clean -> encode -> scale + split -> simpan CSV.

    Mengembalikan (X_train, X_test, y_train, y_test) yang siap dilatih.
    """
    df = load_data(input_path)
    df = clean_data(df)
    X, y = encode_features(df)
    X_train, X_test, y_train, y_test = scale_split(X, y, output_dir, test_size)

    # Simpan hasil sebagai CSV siap latih (fitur + target dalam satu file).
    os.makedirs(output_dir, exist_ok=True)
    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train.values
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    # Gabungan lengkap untuk arsip/monitoring.
    full_df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    full_df.to_csv(os.path.join(output_dir, "telco_clean.csv"), index=False)

    print(f"[OK] Preprocessing selesai. Output -> {output_dir}/")
    print(f"     train.csv : {train_df.shape}")
    print(f"     test.csv  : {test_df.shape}")
    print(f"     fitur     : {X_train.shape[1]} kolom")
    print(f"     distribusi target train:\n{y_train.value_counts(normalize=True).round(3).to_dict()}")

    return X_train, X_test, y_train, y_test


def parse_args():
    parser = argparse.ArgumentParser(description="Otomatisasi preprocessing Telco Churn")
    parser.add_argument(
        "--input",
        default=os.path.join(os.path.dirname(__file__), "..", "telco_raw.csv"),
        help="Path ke dataset mentah (CSV).",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "telco_preprocessing"),
        help="Direktori output data hasil preprocessing.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_data(args.input, args.output, args.test_size)
