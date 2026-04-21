
"""
preprocess.py
-------------
Purpose: Convert TB case records from DataFrame into descriptive text strings.
"""

import pandas as pd
from Ingest import load_tb_data

def row_to_text(row: pd.Series) -> str:
    """
    Convert a single TB case row into a descriptive text string.
    """
    return (
        f"Patient {row['Serial Number']} registered in {row['County']} "
        f"at {row['Health Facility']} in {row['Year']} Q{row['Quarter']}. "
        f"Sex: {row['Sex M/F']}, Age: {row['Age on Registration']}, "
        f"Type of TB: {row['Type of TB P/EP']}, Outcome: {row['Treatment Outcome']}."
    )

def preprocess_tb_data(file_path: str) -> list[str]:
    """
    Load TB data and convert each row into descriptive text.
    """
    df = load_tb_data(file_path)
    texts = [row_to_text(r) for _, r in df.iterrows()]
    return texts


if __name__ == "__main__":
    csv_path = "DSTB_Register_2025.csv"
    texts = preprocess_tb_data(csv_path)

    print("✅ Preprocessing complete!")
    print("Sample record:\n", texts[0])
    print(f"\nTotal processed records: {len(texts)}")
