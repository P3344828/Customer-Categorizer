import pandas as pd
import joblib
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.data_preprocessing import preprocess_data, apply_iqr_capping, scale_features
from src.segmentation import perform_pca, perform_clustering
from src.model_training import train_best_model
from src.model_evaluation import evaluate_model
from src.exception import CustomerException
from src.logger import logging

def main():
    try:
        logging.info("Starting pipeline execution...")
        
        # 1. Load Data
        print("Loading dataset...")
        logging.info("Loading dataset from notebooks/marketing_campaign.csv...")
        df = pd.read_csv("notebooks/marketing_campaign.csv", sep='\t')
        
        # 2. Preprocess Data
        print("Preprocessing data...")
        logging.info("Preprocessing data...")
        df = preprocess_data(df)
        
        # Handle Outliers in continuous features
        cont_features = ["Income", "Wines", "Fruits", "Meat", "Fish", "Sweets", "Gold", "Age", "Total_Spending"]
        df = apply_iqr_capping(df, cont_features)
        
        # Drop 'Response' if it's there, as we don't want it interfering
        if 'Response' in df.columns:
            df = df.drop(columns=['Response'])
            
        if 'ID' in df.columns:
            df = df.drop(columns=['ID'])
            
        print("Shape after preprocessing:", df.shape)
        logging.info(f"Preprocessed shape: {df.shape}")
        
        # 3. Clustering (To generate Target 'Cluster')
        print("Applying Dimensionality Reduction and Clustering...")
        logging.info("Scaling features and applying PCA & KMeans clustering...")
        df_scaled, scaler = scale_features(df)
        pca_df, pca_model = perform_pca(df_scaled)
        clusters, kmeans_model = perform_clustering(pca_df)
        
        # Assign clusters to dataframe
        df['Cluster'] = clusters
        
        # 4. Prepare Features (X) and Target (y) for Classification
        X = df.drop(columns=['Cluster'])
        y = df['Cluster']
        
        # 5. Train-Test Split
        # Using the same scaler generated from clustering to scale input features for classification
        X_scaled = scaler.transform(X)
        
        # Save the scaler for FastAPI App
        os.makedirs("models", exist_ok=True)
        joblib.dump(scaler, "models/scaler.pkl")
        logging.info("Scaler model saved successfully.")
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # 6. Train Classification Model (CatBoost)
        model = train_best_model(X_train, y_train)
        
        # 7. Evaluate
        print("\n--- Final Performance ---")
        logging.info("Evaluating classifier performance on test set...")
        evaluate_model(model, X_test, y_test)
        
        print("\n✅ Pipeline execution complete. System ready for deployment.")
        logging.info("Pipeline execution complete. Ready for deployment.")
    except Exception as e:
        logging.error("Pipeline run failed")
        raise CustomerException(e, sys)

if __name__ == "__main__":
    main()

