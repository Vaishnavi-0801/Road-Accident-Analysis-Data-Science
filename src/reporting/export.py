import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_time_series(df):
    """
    Analyzes accident trends over time (Phase 7).
    """
    print("\nStarting Time Series Analysis...")
    
    # 1. Resample by Month
    # Count accidents per month
    monthly_trends = df.set_index('date').resample('ME').size()
    
    plt.figure(figsize=(12, 6))
    monthly_trends.plot(kind='line', marker='o', color='teal', linewidth=2)
    plt.title('Monthly Accident Trends (2022-2025)', fontsize=15)
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Number of Accidents', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('c:/DV_CP/plots/monthly_trends.png')
    print("Saved: plots/monthly_trends.png")
    plt.close()

    # 2. Weekday vs Weekend Analysis
    plt.figure(figsize=(8, 6))
    sns.countplot(data=df, x='day_of_week', order=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], palette='magma')
    plt.title('Accidents by Day of Week', fontsize=15)
    plt.savefig('c:/DV_CP/plots/accidents_by_day.png')
    print("Saved: plots/accidents_by_day.png")
    plt.close()

    print("Time series analysis completed.")

def export_for_dashboard(df):
    """
    Saves the final processed dataset for Power BI (Phase 8).
    """
    print("\nExporting final dataset for Power BI...")
    
    # Ensure columns are clean and properly named
    output_path = 'c:/DV_CP/data/processed/processed_accidents.csv'
    df.to_csv(output_path, index=False)
    
    print(f"Success! Final dataset saved to: {output_path}")
    print(f"Total columns exported: {len(df.columns)}")

def perform_comparative_analysis(df, gov_path):
    """
    Compares current state-wise casualties with historical government data.
    """
    print("\nStarting Comparative Analysis (Historical vs Current)...")
    
    if not os.path.exists(gov_path):
        print("Warning: Government dataset not found for comparison.")
        return

    # Load Gov Data
    gov_df = pd.read_csv(gov_path)
    
    # Calculate current state-wise casualties
    current_state_stats = df.groupby('state')['casualties'].sum().reset_index()
    
    # Map government data (using 2016 as the latest reference)
    gov_2016 = gov_df[['State/ UT', '2016']].rename(columns={'State/ UT': 'state', '2016': 'historical_2016'})
    
    # Merge for comparison
    comparison = pd.merge(current_state_stats, gov_2016, on='state', how='inner')
    
    plt.figure(figsize=(10, 6))
    comparison.set_index('state').plot(kind='bar', figsize=(12,6))
    plt.title('Comparison: Current Sample Casualties vs 2016 Historical Data', fontsize=15)
    plt.ylabel('Casualty Count')
    plt.savefig('c:/DV_CP/plots/historical_comparison.png')
    print("Saved: plots/historical_comparison.png")
    plt.close()
    
    print("Comparative analysis completed.")

if __name__ == "__main__":
    from src.data_processing.load_data import load_accident_data
    from src.data_processing.preprocessing import preprocess_data
    from src.data_processing.feature_engineering import create_features
    from src.models.clustering import run_clustering
    from src.models.regression import run_regression
    from src.models.classification import run_classification
    
    # Final step in the local testing pipeline
    data = load_accident_data('c:/DV_CP/data/raw/indian_roads_dataset.csv')
    data = preprocess_data(data)
    data = create_features(data)
    data = run_clustering(data)
    run_regression(data)
    run_classification(data)
    
    perform_time_series(data)
    export_for_dashboard(data)
    perform_comparative_analysis(data, 'c:/DV_CP/data/raw/roadac_Total_No_of_Persons_Injured_in_Road_Accidents_in_2003_to_2016.csv')
