import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

def perform_advanced_analysis(df):
    """
    Demonstrates advanced analytical topics: CI, AUC-ROC, Hierarchical Indexing, Sampling.
    """
    print("\n--- ADVANCED ANALYTICAL MODULE ---")

    # 1. CONFIDENCE INTERVALS
    data = df['casualties']
    mean = np.mean(data)
    confidence = 0.95
    std_err = stats.sem(data)
    h = std_err * stats.t.ppf((1 + confidence) / 2., len(data)-1)
    print(f"95% Confidence Interval for Casualties: ({mean-h:.4f}, {mean+h:.4f})")

    # 2. HIERARCHICAL INDEXING
    print("\nDemonstrating Hierarchical Indexing (Multi-Index)...")
    hierarchical_df = df.groupby(['state', 'city'])[['casualties', 'risk_score']].mean()
    print(hierarchical_df.head(10))
    # Save to CSV to show as a result
    hierarchical_df.to_csv('c:/DV_CP/data/processed/hierarchical_stats.csv')

    # 3. VECTORIZED STRING OPERATIONS
    print("\nDemonstrating Vectorized String Operations...")
    df['city_cleaned'] = df['city'].str.strip().str.title()
    print("City names standardized using .str.title()")

    # 4. SAMPLING & SAMPLING DISTRIBUTION
    print("\nDemonstrating Sampling Distribution (Central Limit Theorem)...")
    sample_means = []
    for _ in range(1000):
        sample = df['risk_score'].sample(n=50) # Sample size 50
        sample_means.append(sample.mean())
    
    plt.figure(figsize=(10, 6))
    sns.histplot(sample_means, kde=True, color='purple')
    plt.title('Sampling Distribution of the Mean (Risk Score)', fontsize=15)
    plt.axvline(np.mean(sample_means), color='red', linestyle='--', label='Mean of Sample Means')
    plt.legend()
    plt.savefig('c:/DV_CP/plots/sampling_distribution.png')
    print("Saved: plots/sampling_distribution.png")
    plt.close()

    # 5. AUC-ROC CURVE (Tutorial #5)
    print("\nGenerating AUC-ROC Curve for Classification...")
    le = LabelEncoder()
    X = df[['hour', 'temperature', 'vehicles_involved', 'casualties']]
    y = le.fit_transform(df['accident_severity'])
    classes = le.classes_
    
    # Binarize labels for multi-class ROC
    y_bin = label_binarize(y, classes=[0, 1, 2])
    n_classes = y_bin.shape[1]

    X_train, X_test, y_train, y_test = train_test_split(X, y_bin, test_size=0.2, random_state=42)
    
    classifier = RandomForestClassifier(n_estimators=50, random_state=42)
    from sklearn.multiclass import OneVsRestClassifier
    ovr_clf = OneVsRestClassifier(classifier)
    y_score = ovr_clf.fit(X_train, y_train).predict_proba(X_test)

    # Plot ROC curves
    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'ROC curve of class {classes[i]} (area = {roc_auc:0.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-class AUC-ROC Curve', fontsize=15)
    plt.legend(loc="lower right")
    plt.savefig('c:/DV_CP/plots/auc_roc_curve.png')
    print("Saved: plots/auc_roc_curve.png")
    plt.close()

    # 6. VISUALIZING ERRORS & ANNOTATION
    plt.figure(figsize=(10, 6))
    city_means = df.groupby('city')['risk_score'].mean()
    city_errors = df.groupby('city')['risk_score'].std()
    
    plt.bar(city_means.index, city_means.values, yerr=city_errors, capsize=5, color='skyblue')
    plt.title('Mean Risk Score by City with Error Bars (Std Dev)', fontsize=15)
    
    # Annotation
    max_val = city_means.max()
    max_city = city_means.idxmax()
    plt.annotate(f'Peak Risk: {max_val:.2f}', 
                 xy=(max_city, max_val), 
                 xytext=(max_city, max_val + 0.1),
                 arrowprops=dict(facecolor='black', shrink=0.05),
                 fontsize=12, color='red')
    
    plt.savefig('c:/DV_CP/plots/error_bars_annotation.png')
    print("Saved: plots/error_bars_annotation.png")
    plt.close()

    print("\nSyllabus compliance demonstration completed.")

if __name__ == "__main__":
    from src.data_processing.load_data import load_accident_data
    from src.data_processing.preprocessing import preprocess_data
    from src.data_processing.feature_engineering import create_features
    
    data = load_accident_data('c:/DV_CP/data/raw/indian_roads_dataset.csv')
    data = preprocess_data(data)
    data = create_features(data)
    perform_advanced_analysis(data)
