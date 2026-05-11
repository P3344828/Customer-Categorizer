import pytest
import pandas as pd
import numpy as np
import os
from src.data_preprocessing import preprocess_data, apply_iqr_capping

def test_preprocessing():
    # Test cleaning logic
    data = {
        'ID': [1, 2],
        'Year_Birth': [1980, 1900],
        'Income': [50000, 700000],
        'Dt_Customer': ['04-09-2012', '15-06-2014'],
        'Education': ['Graduation', 'PhD'],
        'Marital_Status': ['Single', 'Together'],
        'Kidhome': [1, 0],
        'Teenhome': [0, 1],
        'MntWines': [100, 50],
        'MntFruits': [10, 5],
        'MntMeatProducts': [20, 10],
        'MntFishProducts': [5, 2],
        'MntSweetProducts': [5, 2],
        'MntGoldProds': [5, 2],
        'NumWebPurchases': [1, 2],
        'NumCatalogPurchases': [1, 2],
        'NumStorePurchases': [1, 2],
        'NumDealsPurchases': [1, 2],
        'AcceptedCmp1': [0, 0],
        'AcceptedCmp2': [0, 0],
        'AcceptedCmp3': [0, 0],
        'AcceptedCmp4': [0, 0],
        'AcceptedCmp5': [0, 0],
    }
    df = pd.DataFrame(data)
    df_cleaned = preprocess_data(df)
    
    # Check if Age was calculated
    assert 'Age' in df_cleaned.columns
    # Verify cols_to_drop were dropped
    assert 'Year_Birth' not in df_cleaned.columns

def test_iqr_capping():
    # Test outlier handling
    data = {'Income': [1000, 2000, 3000, 1000000]}
    df = pd.DataFrame(data)
    df_capped = apply_iqr_capping(df, ['Income'])
    
    # Check if max income is capped and no longer 1000000
    assert df_capped['Income'].max() < 1000000


