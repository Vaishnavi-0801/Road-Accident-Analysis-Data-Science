import matplotlib.pyplot as plt
import seaborn as sns

def perform_geospatial_analysis(df):
    """
    Visualizes the geospatial distribution of accidents.
    """
    print("\nStarting Geospatial Analysis...")
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df, x='longitude', y='latitude', hue='accident_severity', palette='Set1', alpha=0.5)
    plt.title('Geospatial Distribution of Accidents (Colored by Severity)', fontsize=15)
    plt.savefig('c:/DV_CP/plots/geospatial_distribution.png')
    print("Saved: plots/geospatial_distribution.png")
    plt.close()
