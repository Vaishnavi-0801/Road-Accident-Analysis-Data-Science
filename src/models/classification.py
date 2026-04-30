import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

def run_classification(df):
    """
    Runs Random Forest Classification to predict accident_severity.
    """
    print("\nRunning Random Forest Classification (Severity Prediction)...")
    
    # Label Encoding for Categorical columns
    le = LabelEncoder()
    df_temp = df.copy()
    for col in ['weather', 'road_type', 'traffic_density']:
        df_temp[col] = le.fit_transform(df_temp[col])
    
    X = df_temp[['hour', 'temperature', 'vehicles_involved', 'casualties', 'weather', 'road_type', 'traffic_density']]
    y = le.fit_transform(df_temp['accident_severity'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    print(f"Classification Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    
    # Confusion Matrix Visualization
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix for Severity Classification')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig('c:/DV_CP/plots/confusion_matrix.png')
    print("Saved: plots/confusion_matrix.png")
    plt.close()
    return clf
