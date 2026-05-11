# 🕵️ Customer Categorizer & Segmentation System
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Framework-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![CatBoost](https://img.shields.io/badge/ML-CatBoost-orange.svg)](https://catboost.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Project Overview
This is a high-performance **Customer Personality Analysis & Segmentation** system designed to decode complex behavioral patterns. By leveraging advanced clustering (PCA + K-Means) and state-of-the-art classification (CatBoost), the system automatically categorizes customers into distinct behavior profiles with **95%+ accuracy**.

## 🎯 Problem Statement
Marketing departments often waste budget by sending generic campaigns to all customers, leading to low conversion rates and customer fatigue. The challenge is to identify distinct customer personas based on their demographic and purchasing behavior so that marketing efforts can be targeted and personalized.

## 💡 The Solution
This project solves the problem in two phases:
1. **Unsupervised Segmentation**: Uses PCA and K-Means Clustering to group customers into 4 distinct Behavior Profiles based on historical spending.
2. **Supervised Categorization**: Trains a CatBoost Classifier on the resulting clusters to instantly predict the exact segment of any new, unseen customer via a real-time web interface.

---

## 🛠️ Technology Stack
| Layer | Technologies |
| :--- | :--- |
| **Data Engine** | Pandas, NumPy, Scikit-Learn |
| **Predictive AI** | **CatBoost (Champion)**, XGBoost, Random Forest |
| **Clustering** | K-Means, Agglomerative, DBSCAN, PCA |
| **Deployment** | FastAPI, Uvicorn, Jinja2 |
| **Statistics** | VIF Analysis, IQR Capping, Silhouette Analysis |

---

## 🚀 Key Features
*   **Intelligent Preprocessing**: Automated handling of Age, Education encoding, and Household composition.
*   **Outlier Neutralization**: Robust IQR Capping (Winsorization) to ensure model stability.
*   **Advanced Analytics**: VIF (Variance Inflation Factor) analysis to eliminate multicollinearity.
*   **Precision Targeting**: 95.3% accuracy in predicting the exact customer behavior cluster.
*   **Real-time API**: A high-performance FastAPI prediction portal for instant customer profiling.

---

## 📂 Project Architecture
```bash
├── app/                    # Web Templates (HTML/CSS)
├── data/                   # Dataset (marketing_campaign.csv)
├── src/                    # Modular Pipeline (Preprocessing, Training, Eval)
├── models/                 # Serialized AI Brains (.pkl)
├── notebooks/              # Elite Research Notebooks (EDA, Engineering)
├── main.py                 # System Orchestrator
└── app/main.py             # Real-time Prediction API (FastAPI)
```

---

## 🛠️ Installation & Usage

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline
```bash
python main.py
```
*This command executes the entire lifecycle: Data Load → Feature Engineering → Scaling → Training → Evaluation.*

### 3. Launch Prediction Portal
```bash
uvicorn app.main:app --reload
```
Visit [http://localhost:8000](http://localhost:8000) to use the real-time segmentation engine.

---

## 📊 Performance Summary
*   **Best Model**: CatBoost Classifier
*   **Accuracy**: 95.31%
*   **F1-Score**: 95.31%
*   **Segments Discovered**: 4 Distinct Customer Personas (via K-Means & PCA)

### Model Comparison
During the research phase, multiple algorithms were evaluated. CatBoost emerged as the clear winner due to its native handling of data variance and superior F1-score:
- **CatBoost Classifier**: 95.31%
- **Random Forest**: 94.64%
- **XGBoost**: 94.42%
- **Gradient Boosting**: 93.75%
- **Decision Tree**: 92.41%


