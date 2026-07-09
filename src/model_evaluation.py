import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import confusion_matrix, silhouette_score
import joblib
from src.exception import CustomerException
from src.logger import logging

def save_visualizations(df, pca_df, cluster_model, response_model):
    """Save visualizations for stakeholders."""
    try:
        logging.info("Saving visualizations to reports/ directory...")
        os.makedirs("reports", exist_ok=True)
        
        # 1. 3D Cluster Visualization (Static version for report)
        fig = px.scatter_3d(pca_df, x='PC1', y='PC2', z='PC3', color=df['Cluster'].astype(str),
                            title='3D Customer Segments')
        fig.write_image("reports/cluster_3d.png")
        
        # 2. Hierarchical Dendrogram
        plt.figure(figsize=(10, 6))
        sample_data = pca_df.sample(min(100, len(pca_df)), random_state=42)
        linked = linkage(sample_data, 'ward')
        dendrogram(linked)
        plt.title('Hierarchical Clustering Dendrogram')
        plt.savefig("reports/dendrogram.png")
        plt.close()
        
        # 3. Feature Importance 
        if hasattr(response_model, 'feature_importances_'):
            importances = response_model.feature_importances_
            features = df.drop(['Response', 'Cluster'], axis=1, errors='ignore').columns
            feat_df = pd.DataFrame({'Feature': features, 'Importance': importances})
            feat_df = feat_df.sort_values(by='Importance', ascending=False).head(10)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(data=feat_df, x='Importance', y='Feature', palette='viridis')
            plt.title('Top 10 Drivers of Campaign Response')
            plt.tight_layout()
            plt.savefig("reports/feature_importance.png")
            plt.close()
            
        logging.info("Reports saved to 'reports/' directory successfully.")
    except Exception as e:
        logging.error("Exception occurred during saving visualizations")
        raise CustomerException(e, sys)

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model on test data and prints performance metrics.
    """
    try:
        logging.info("Evaluating model performance...")
        from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
        
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy Score: {accuracy:.4f}")
        logging.info(f"Model accuracy score: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        os.makedirs("reports", exist_ok=True)
        plt.savefig("reports/confusion_matrix.png")
        plt.close()
        logging.info("Model evaluation completed and confusion matrix saved.")
        return accuracy
    except Exception as e:
        logging.error("Exception occurred during model evaluation")
        raise CustomerException(e, sys)


