"""
ingest.py
----------
Purpose: Load TB case data from a CSV file into a Pandas DataFrame.
"""
import pandas as pd
from pathlib import Path

def load_tb_data(file_path: str | Path) -> pd.DataFrame:
    """
    Reads the TB CSV file and returns a Pandas DataFrame.
    
    Args:
        file_path (str | Path): Path to the CSV file.
    
    Returns:
        pd.DataFrame: Loaded TB case data.
    """
    df = pd.read_csv(file_path, encoding="latin1")

    return df

if __name__ == "__main__":
     # Replace with the actual path to your CSV file
    csv_path = "DSTB_Register_2025.csv"

    # Load the data
    tb_df = load_tb_data(csv_path)
    
    # Preview the first 5 rows
    print("✅ TB data loaded successfully!")
    print(tb_df.head())
    print(f"\nTotal records: {len(tb_df)}")