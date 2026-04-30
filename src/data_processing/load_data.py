import pandas as pd
import os

def load_accident_data(file_path):
    """
    Loads the accident dataset from the specified path.
    
    Args:
        file_path (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file at {file_path} was not found.")
    
    print(f"Loading data from: {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Successfully loaded {len(df)} records.")
    return df

if __name__ == "__main__":
    # Test the loading function
    RAW_DATA_PATH = 'c:/DV_CP/data/raw/indian_roads_dataset.csv'
    try:
        data = load_accident_data(RAW_DATA_PATH)
        print("\n--- Dataset Preview ---")
        print(data.head())
    except Exception as e:
        print(f"Error: {e}")