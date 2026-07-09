import pandas as pd
import numpy as np
from datetime import datetime
import sys
from src.exception import CustomerException
from src.logger import logging

def preprocess_data(df):
    """
    Standardized Preprocessing Pipeline for Marketing Data.
    Includes: Feature Engineering, Ordinal Encoding, and Null Imputation.
    """
    try:
        logging.info("Preprocessing starting...")
        
        # 1. Feature Engineering
        # Calculate Age based on reference year 2022
        df['Age'] = 2022 - df['Year_Birth']
        
        # 2. Ordinal Encoding for Education
        edu_map = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
        df["Education"] = df["Education"].replace(edu_map)
        df["Education"] = pd.to_numeric(df["Education"], errors='coerce').fillna(0).astype(int)
        
        # 3. Binary Encoding for Marital Status
        mar_map = {"Married": 1, "Together": 1, "Absurd": 0, "Widow": 0, "YOLO": 0, "Divorced": 0, "Single": 0, "Alone": 0}
        df['Marital_Status'] = df['Marital_Status'].replace(mar_map)
        df['Marital_Status'] = pd.to_numeric(df['Marital_Status'], errors='coerce').fillna(0).astype(int)
        
        # 4. Household Features
        df['Children'] = df['Kidhome'] + df['Teenhome']
        df['Family_Size'] = df['Marital_Status'] + df['Children'] + 1
        df["Parental Status"] = np.where(df["Children"] > 0, 1, 0)
        
        # 5. Aggregated Spending & Promotions
        df['Total_Spending'] = df[["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]].sum(axis=1)
        df["Total Promo"] = df[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1)
        
        # 6. Seniority Calculation (Tenure)
        df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
        df['Days_as_Customer'] = (datetime.now() - df['Dt_Customer']).dt.days
        
        # 7. Cleaning and Final Column Renaming
        rename_dict = {
            "Marital_Status": "Marital Status",
            "MntWines": "Wines", "MntFruits": "Fruits", "MntMeatProducts": "Meat",
            "MntFishProducts": "Fish", "MntSweetProducts": "Sweets", "MntGoldProds": "Gold",
            "NumWebPurchases": "Web", "NumCatalogPurchases": "Catalog", 
            "NumStorePurchases": "Store", "NumDealsPurchases": "Discount Purchases"
        }
        df.rename(columns=rename_dict, inplace=True)
        
        # Drop raw redundant columns
        cols_to_drop = ['Year_Birth', 'Kidhome', 'Teenhome', 'Dt_Customer']
        df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)
        
        # 8. Handling Null Values
        df['Income'] = df['Income'].fillna(df['Income'].median())
        
        # Select only the exact 21 features used in the pipeline
        final_cols = ["Age", "Education", "Marital Status", "Parental Status", "Children", 
                      "Income", "Total_Spending", "Days_as_Customer", "Recency", "Wines", 
                      "Fruits", "Meat", "Fish", "Sweets", "Gold", "Web", "Catalog", 
                      "Store", "Discount Purchases", "Total Promo", "NumWebVisitsMonth"]
        
        # Also keep 'ID' or 'Response' if needed for evaluation later, but typically we return just features.
        cols_to_keep = [c for c in final_cols if c in df.columns]
        
        logging.info("Preprocessing completed successfully.")
        return df[cols_to_keep]
    except Exception as e:
        logging.error("Exception occurred during preprocessing")
        raise CustomerException(e, sys)

def apply_iqr_capping(df, features):
    """
    Limits the impact of outliers using IQR capping (Winsorization).
    """
    try:
        logging.info(f"Applying IQR capping for features: {features}")
        for col in features:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            upper_bound = Q3 + 1.5 * IQR
            lower_bound = Q1 - 1.5 * IQR
            df[col] = np.where(df[col] > upper_bound, upper_bound, 
                      np.where(df[col] < lower_bound, lower_bound, df[col]))
        logging.info("IQR capping applied successfully.")
        return df
    except Exception as e:
        logging.error("Exception occurred during IQR capping")
        raise CustomerException(e, sys)

from sklearn.preprocessing import StandardScaler

def scale_features(df):
    """Scale features for clustering."""
    try:
        logging.info("Scaling features...")
        scaler = StandardScaler()
        scaled_df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
        logging.info("Features scaled successfully.")
        return scaled_df, scaler
    except Exception as e:
        logging.error("Exception occurred during feature scaling")
        raise CustomerException(e, sys)


