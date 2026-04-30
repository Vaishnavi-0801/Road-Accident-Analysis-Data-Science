import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def run_clustering(df):
    """
    Runs K-Means clustering to identify accident hotspots.
    """
    print("\nRunning K-Means Clustering (Hotspot Detection)...")
    coords = df[['latitude', 'longitude']]
    
    # Finding optimal K using Elbow Method
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(coords)
        wcss.append(kmeans.inertia_)
    
    # Plot Elbow Curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method for Optimal K', fontsize=15)
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('WCSS')
    plt.savefig('c:/DV_CP/plots/elbow_method.png')
    print("Saved: plots/elbow_method.png")
    plt.close()

    # Apply K-Means with K=5
    kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
    df['hotspot_cluster'] = kmeans.fit_predict(coords)
    print("Clustering completed. Hotspot labels assigned.")
    return df
