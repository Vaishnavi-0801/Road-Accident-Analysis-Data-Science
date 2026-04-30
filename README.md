# Road Accident Analysis and Risk Mapping

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Data Science](https://img.shields.io/badge/Data-Science-green.svg)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange.svg)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-yellow.svg)

An end-to-end Data Science project analyzing **20,000+ road accident records** in India. This project integrates statistical validation, geospatial intelligence, and machine learning to identify risk patterns and predict accident outcomes.

## 🚀 Key Features
- **Geospatial Hotspot Detection**: Mathematical identification of accident-prone zones using K-Means Clustering.
- **Predictive Modeling**: 
    - **Regression**: Predicting Risk Scores using environmental and temporal features.
    - **Classification**: Predicting Accident Severity (Minor/Moderate/Severe) with Random Forest.
- **Inferential Statistics**: Statistical hypothesis testing (T-tests) to validate safety trends.
- **Advanced Visualization**: 10+ professional analytical plots including AUC-ROC curves, Interaction Heatmaps, and Sampling Distributions.
- **Interactive Streamlit UI**: A live web application to browse analysis and predict accident severity in real-time.
- **Interactive Dashboard**: A comprehensive Power BI dashboard for real-time safety monitoring.

## 📁 Project Structure
```text
├── main.py                    # Central Orchestration Engine
├── src/
│   ├── data_processing/       # Load, Preprocess, Feature Engineering
│   ├── analysis/              # EDA, Geospatial, Advanced Stats
│   ├── models/                # Clustering, Regression, Classification
│   └── reporting/             # Export & Dashboard formatting
├── data/
│   ├── raw/                   # Original Datasets
│   └── processed/             # Dashboard-ready CSVs
└── plots/                     # Generated Visualizations & Insights
```

## 🛠️ Tech Stack
- **Languages**: Python
- **Libraries**: Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn, Scipy
- **Visualization**: Power BI
- **Statistics**: Inferential (T-tests, P-values), Descriptive

## 📊 Quick Start
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/Road-Accident-Analysis.git
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the full pipeline:
   ```bash
   python main.py
   ```

## 📈 Sample Insights
- **Hotspots**: Successfully identified 5 high-risk zones across 8 major Indian cities.
- **Temporal Trends**: Significant spike in moderate accidents during the 17:00 - 20:00 (Evening) window.
- **Statistical Fact**: We rejected the null hypothesis for Weekend vs Weekday casualties (P-value < 0.05).

---
*Built as a comprehensive academic project for Data Analytics and Visualization.*
