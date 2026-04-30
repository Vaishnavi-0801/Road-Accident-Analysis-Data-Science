import pandas as pd
import numpy as np
from scipy import stats

def create_features(df):
    """
    Creates new features to enhance analysis and machine learning models.
    
    Args:
        df (pd.DataFrame): The preprocessed dataframe.
        
    Returns:
        pd.DataFrame: Dataframe with new features.
    """
    print("\nStarting Feature Engineering...")
    
    # 1. Extract Month
    # Useful for time-series and seasonal analysis
    df['month'] = df['date'].dt.month_name()
    
    # 2. Categorize Time (Morning, Afternoon, Evening, Night)
    # Hour bins: 0-4 (Night), 5-11 (Morning), 12-16 (Afternoon), 17-20 (Evening), 21-23 (Night)
    bins = [-1, 4, 11, 16, 20, 24]
    labels = ['Night', 'Morning', 'Afternoon', 'Evening', 'Night']
    # Note: 'Night' appears twice to cover 0-4 and 21-23
    # Using pd.cut with ordered=False to allow duplicate labels
    df['time_category'] = pd.cut(df['hour'], bins=bins, labels=labels, ordered=False)
    
    # 3. Categorize Risk Level (Low, Medium, High)
    risk_bins = [0, 0.3, 0.7, 1.1]
    risk_labels = ['Low', 'Medium', 'High']
    df['risk_level'] = pd.cut(df['risk_score'], bins=risk_bins, labels=risk_labels, right=False)
    
    # 4. DERIVED IMPACT METRIC: Safety Index (Higher is Safer)
    # Formula: 1 - (Normalized Casualties * 0.7 + Normalized Risk Score * 0.3)
    norm_casualties = (df['casualties'] - df['casualties'].min()) / (df['casualties'].max() - df['casualties'].min())
    df['safety_index'] = 1 - (norm_casualties * 0.7 + df['risk_score'] * 0.3)
    
    print("Feature engineering (Advanced) completed successfully.")
    return df

def generate_derived_stats(df):
    """
    Creates derived summary datasets (similar to player_stats in IPL project).
    """
    print("\nGenerating Derived Location Statistics...")
    
    city_stats = df.groupby('city').agg({
        'accident_id': 'count',
        'casualties': 'sum',
        'risk_score': 'mean',
        'safety_index': 'mean'
    }).rename(columns={'accident_id': 'total_accidents'})
    
    # Calculate 'Impact Score' for each city
    city_stats['severity_impact'] = (city_stats['casualties'] / city_stats['total_accidents']) * (1 - city_stats['safety_index'])
    
    city_stats.to_csv('c:/DV_CP/data/processed/city_impact_stats.csv')
    print("Saved: data/processed/city_impact_stats.csv")
    return city_stats

if __name__ == "__main__":
    from src.data_processing.load_data import load_accident_data
    from src.data_processing.preprocessing import preprocess_data
    
    # Load and Preprocess for testing
    RAW_DATA_PATH = 'c:/DV_CP/data/raw/indian_roads_dataset.csv'
    data = load_accident_data(RAW_DATA_PATH)
    data = preprocess_data(data)
    
    # Test feature engineering
    data = create_features(data)
    
    print("\n--- New Features Preview ---")
    print(data[['date', 'month', 'hour', 'time_category', 'risk_score', 'risk_level']].head(10))
    
    print("\nFeature Value Counts:")
    print("\nTime Categories:")
    print(data['time_category'].value_counts())
    print("\nRisk Levels:")
    print(data['risk_level'].value_counts())