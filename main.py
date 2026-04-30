from src.data_processing.load_data import load_accident_data
from src.data_processing.preprocessing import preprocess_data
from src.data_processing.feature_engineering import create_features, generate_derived_stats
from src.analysis.eda import perform_eda
from src.analysis.geospatial import perform_geospatial_analysis
from src.analysis.advanced_analysis import perform_advanced_analysis
from src.models.clustering import run_clustering
from src.models.regression import run_regression
from src.models.classification import run_classification
from src.reporting.export import perform_time_series, export_for_dashboard, perform_comparative_analysis
import os

def main():
    print("==================================================")
    print("   ROAD ACCIDENT ANALYSIS & RISK MAPPING SYSTEM   ")
    print("==================================================\n")

    # Paths
    RAW_DATA_PATH = 'data/raw/indian_roads_dataset.csv'
    
    # Execute Pipeline
    try:
        # Phase 1 & 2: Loading & Cleaning
        df = load_accident_data(RAW_DATA_PATH)
        df = preprocess_data(df)
        
        # Phase 2: Feature Engineering
        df = create_features(df)
        derived_stats = generate_derived_stats(df)
        
        # Phase 3 & 4: Statistical Analysis & Visualization
        perform_eda(df)
        
        # Phase 5 & 6: Geospatial & ML Models
        perform_geospatial_analysis(df)
        df = run_clustering(df)
        run_regression(df)
        run_classification(df)
        
        # Phase 7: Time Series Analysis
        perform_time_series(df)
        
        # Phase 8: Export & Comparison
        export_for_dashboard(df)
        GOV_DATA_PATH = 'data/raw/roadac_Total_No_of_Persons_Injured_in_Road_Accidents_in_2003_to_2016.csv'
        perform_comparative_analysis(df, GOV_DATA_PATH)
        
        # Advanced Analysis
        perform_advanced_analysis(df)
        
        print("\n" + "="*50)
        print("PIPELINE EXECUTED SUCCESSFULLY!")
        print("Check the 'plots/' folder for visualizations.")
        print("Use 'data/processed/processed_accidents.csv' for Power BI.")
        print("="*50)
        
    except Exception as e:
        print(f"\nCRITICAL ERROR IN PIPELINE: {e}")

if __name__ == "__main__":
    main()
