import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from yellowbrick.cluster import KElbowVisualizer
import joblib

def perform_pca(df, n_components=3):
    """Reduce dimensions using PCA."""
    pca = PCA(n_components=n_components)
    pca_data = pca.fit_transform(df)
    pca_df = pd.DataFrame(pca_data, columns=[f'PC{i+1}' for i in range(n_components)])
    return pca_df, pca

def perform_clustering(df, algorithm='kmeans', n_clusters=4):
    """Cluster data using specified algorithm."""
    if algorithm == 'kmeans':
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = model.fit_predict(df)
    elif algorithm == 'agglomerative':
        model = AgglomerativeClustering(n_clusters=n_clusters)
        clusters = model.fit_predict(df)
    elif algorithm == 'gaussian':
        model = GaussianMixture(n_components=n_clusters, random_state=42)
        model.fit(df)
        clusters = model.predict(df)
    elif algorithm == 'dbscan':
        model = DBSCAN(eps=0.5, min_samples=5)
        clusters = model.fit_predict(df)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
        
    return clusters, model

if __name__ == "__main__":
    featured_path = "../data/processed/featured_data.csv"
    if os.path.exists(featured_path):
        df = pd.read_csv(featured_path)
        
        # Scaling is usually required before PCA/KMeans
        # For simplicity, we'll assume scaling was done or we do it here
        from data_preprocessing import scale_features
        df_scaled, scaler = scale_features(df)
        
        # PCA
        pca_df, pca_model = perform_pca(df_scaled)
        print("PCA completed.")
        
        # Clustering
        clusters, kmeans_model = perform_clustering(pca_df)
        df['Cluster'] = clusters
        print(f"Clustering completed. Clusters: {np.unique(clusters)}")
        
        # Save models and results
        os.makedirs("../models", exist_ok=True)
        joblib.dump(pca_model, "../models/pca_model.pkl")
        joblib.dump(kmeans_model, "../models/kmeans_model.pkl")
        joblib.dump(scaler, "../models/scaler.pkl")
        
        df.to_csv("../data/processed/segmented_data.csv", index=False)
        print("Segmented data saved to data/processed/segmented_data.csv")
    else:
        print("Featured data not found.")
