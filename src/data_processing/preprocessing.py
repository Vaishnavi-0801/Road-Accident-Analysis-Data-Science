import pandas as pd

def preprocess_data(df):
    """
    Cleans the dataset by handling missing values, duplicates, and type conversions.
    
    Args:
        df (pd.DataFrame): The raw dataframe.
        
    Returns:
        pd.DataFrame: Preprocessed dataframe.
    """
    print("\nStarting Data Preprocessing...")
    
    # 1. Handle Missing Values
    # 'festival' has many NaNs which represent non-festival days
    df['festival'] = df['festival'].fillna('Regular Day')
    
    # 2. Remove Duplicates
    initial_count = len(df)
    df = df.drop_duplicates()
    final_count = len(df)
    if initial_count > final_count:
        print(f"Removed {initial_count - final_count} duplicate records.")
    else:
        print("No duplicate records found.")
    
    # 3. Convert Date and Time columns
    # Ensure they are in datetime format for easier analysis
    df['date'] = pd.to_datetime(df['date'])
    
    # For 'time', we can keep it as string for now or extract components later in feature engineering
    # But let's ensure it's standardized (if needed)
    
    # 4. Basic Validation
    # Ensure coordinates are within plausible ranges for India
    # Lat: 6 to 38, Long: 68 to 98
    invalid_coords = df[(df['latitude'] < 6) | (df['latitude'] > 38) | 
                        (df['longitude'] < 68) | (df['longitude'] > 98)]
    if not invalid_coords.empty:
        print(f"Warning: Found {len(invalid_coords)} records with suspicious GPS coordinates.")
    
    print("Preprocessing completed successfully.")
    return df

if __name__ == "__main__":
    from src.data_processing.load_data import load_accident_data
    
    # Load data for testing
    RAW_DATA_PATH = 'c:/DV_CP/data/raw/indian_roads_dataset.csv'
    raw_data = load_accident_data(RAW_DATA_PATH)
    
    # Test preprocessing
    clean_data = preprocess_data(raw_data)
    
    print("\n--- Preprocessed Data Info ---")
    print(clean_data.info())
    print("\nMissing values check after preprocessing:")
    print(clean_data.isnull().sum())