import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

def perform_eda(df):
    """
    Performs Statistical Analysis and generates visualizations.
    
    Args:
        df (pd.DataFrame): The feature-engineered dataframe.
    """
    print("\nStarting Exploratory Data Analysis (EDA)...")
    
    # Create plots directory if it doesn't exist
    if not os.path.exists('c:/DV_CP/plots'):
        os.makedirs('c:/DV_CP/plots')

    # --- 1. STATISTICAL ANALYSIS (Phase 3) ---
    print("\n--- Descriptive Statistics for Casualties ---")
    desc_stats = df['casualties'].describe()
    mode_val = df['casualties'].mode()[0]
    print(f"Mean: {desc_stats['mean']:.2f}")
    print(f"Median: {desc_stats['50%']}")
    print(f"Mode: {mode_val}")
    print(f"Std Dev: {desc_stats['std']:.2f}")

    # --- 1.2 INFERENTIAL STATISTICS (Hypothesis Testing) ---
    print("\n--- Inferential Statistics: Hypothesis Testing ---")
    # Hypothesis: Weekends have more casualties than Weekdays
    weekends = df[df['is_weekend'] == 1]['casualties']
    weekdays = df[df['is_weekend'] == 0]['casualties']
    
    t_stat, p_val = stats.ttest_ind(weekends, weekdays)
    print(f"T-statistic: {t_stat:.4f}, P-value: {p_val:.4f}")
    if p_val < 0.05:
        print("RESULT: We REJECT the null hypothesis. There is a SIGNIFICANT difference in casualties between weekends and weekdays.")
    else:
        print("RESULT: We FAIL TO REJECT the null hypothesis. No significant statistical difference between weekends and weekdays.")

    # --- 2. DATA VISUALIZATION (Phase 4) ---
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Accident Severity Distribution (Matplotlib Bar Chart)
    plt.figure(figsize=(10, 6))
    severity_counts = df['accident_severity'].value_counts()
    plt.bar(severity_counts.index, severity_counts.values, color=['#ff9999','#66b3ff','#99ff99'])
    plt.title('Distribution of Accident Severity', fontsize=15)
    plt.xlabel('Severity Level', fontsize=12)
    plt.ylabel('Number of Accidents', fontsize=12)
    plt.savefig('c:/DV_CP/plots/severity_distribution.png')
    print("Saved: plots/severity_distribution.png")
    plt.close()

    # Plot 2: Accidents by Hour (Matplotlib Line Plot)
    plt.figure(figsize=(12, 6))
    hourly_accidents = df.groupby('hour').size()
    plt.plot(hourly_accidents.index, hourly_accidents.values, marker='o', linestyle='-', color='darkblue')
    plt.title('Accident Frequency by Hour of Day', fontsize=15)
    plt.xlabel('Hour (24-hour format)', fontsize=12)
    plt.ylabel('Number of Accidents', fontsize=12)
    plt.xticks(range(0, 24))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('c:/DV_CP/plots/accidents_by_hour.png')
    print("Saved: plots/accidents_by_hour.png")
    plt.close()

    # Plot 3: Weather vs Accidents (Seaborn CountPlot)
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='weather', palette='viridis', order=df['weather'].value_counts().index)
    plt.title('Accidents by Weather Conditions', fontsize=15)
    plt.xticks(rotation=45)
    plt.savefig('c:/DV_CP/plots/weather_accidents.png')
    print("Saved: plots/weather_accidents.png")
    plt.close()

    # Plot 4: Correlation Heatmap (Seaborn)
    plt.figure(figsize=(12, 8))
    # Select only numerical columns for correlation
    numerical_df = df.select_dtypes(include=['int64', 'float64'])
    corr = numerical_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Heatmap of Numerical Features', fontsize=15)
    plt.savefig('c:/DV_CP/plots/correlation_heatmap.png')
    print("Saved: plots/correlation_heatmap.png")
    plt.close()

    # Plot 5: Interaction Analysis (Weather vs Road Type Matchup)
    plt.figure(figsize=(12, 8))
    pivot_risk = df.pivot_table(index='weather', columns='road_type', values='risk_score', aggfunc='mean')
    sns.heatmap(pivot_risk, annot=True, cmap='YlOrRd', fmt='.2f')
    plt.title('Interaction Analysis: Weather vs Road Type (Avg Risk Score)', fontsize=15)
    plt.savefig('c:/DV_CP/plots/weather_road_interaction.png')
    print("Saved: plots/weather_road_interaction.png")
    plt.close()

    print("\nAdvanced EDA completed successfully.")

if __name__ == "__main__":
    from src.data_processing.load_data import load_accident_data
    from src.data_processing.preprocessing import preprocess_data
    from src.data_processing.feature_engineering import create_features
    
    # Complete pipeline for EDA
    data = load_accident_data('c:/DV_CP/data/raw/indian_roads_dataset.csv')
    data = preprocess_data(data)
    data = create_features(data)
    
    perform_eda(data)