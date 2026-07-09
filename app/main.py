import os
import sys

# Absolute path setup to prevent pytest working directory issues and resolve src imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np
import joblib
from src.exception import CustomerException
from src.logger import logging

app = FastAPI()


# Mount static files
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# Setup templates
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Load models and preprocessors
MODELS_PATH = os.path.join(ROOT_DIR, "models")
scaler = None
model = None

try:
    logging.info("FastAPI Application starting and loading model artifacts...")
    scaler = joblib.load(os.path.join(MODELS_PATH, "scaler.pkl"))
    model = joblib.load(os.path.join(MODELS_PATH, "model.pkl"))
    logging.info("Model and Scaler loaded successfully.")
except Exception as e:
    logging.error(f"Error loading model artifacts: {e}")
    print(f"Warning: Models not found at {MODELS_PATH}. Please run training first. Error: {e}")

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/predict")
async def predict(
    request: Request,
    income: float = Form(50000),
    age: int = Form(30),
    children: int = Form(0),
    marital_status: int = Form(1),
    total_spent: float = Form(1000),
    total_purchases: int = Form(10),
    education: int = Form(2)
):
    try:
        logging.info("Received prediction request from frontend.")
        if model is None or scaler is None:
            logging.warning("Prediction aborted: Models are not trained or loaded.")
            return {"error": "Models are not trained. Please run 'python main.py' in the terminal first to train the CatBoost model and generate the scaler."}


        # Safe decomposition of purchases ensuring Web + Catalog + Store = Total Purchases
        web = total_purchases // 2
        catalog = total_purchases // 4
        store = max(0, total_purchases - web - catalog)
        logging.info(f"Decomposed purchases: Total={total_purchases} -> Web={web}, Catalog={catalog}, Store={store}")

        # Reconstruct the 21 features required by the pipeline
        data = {
            'Age': [age],
            'Education': [education],
            'Marital Status': [marital_status], 
            'Parental Status': [1 if children > 0 else 0],
            'Children': [children],
            'Income': [income],
            'Total_Spending': [total_spent],
            'Days_as_Customer': [400], # Median tenure
            'Recency': [50], # Median recency
            'Wines': [total_spent * 0.5], # Approximated based on high correlation
            'Fruits': [total_spent * 0.1], 
            'Meat': [total_spent * 0.2], 
            'Fish': [total_spent * 0.05], 
            'Sweets': [total_spent * 0.05], 
            'Gold': [total_spent * 0.1],
            'Web': [web],
            'Catalog': [catalog],
            'Store': [store],
            'Discount Purchases': [1],
            'Total Promo': [0],
            'NumWebVisitsMonth': [5]
        }

        input_df = pd.DataFrame(data)

        # Apply the same scaling used during training
        scaled_input = scaler.transform(input_df)

        # Final Prediction using CatBoost
        prediction = model.predict(scaled_input)[0]
        
        # Map Cluster 0, 1, 2, 3 to meaningful profiles
        cluster_map = {
            0: "Budget / Value Shopper",
            1: "High-Spending / Premium Customer",
            2: "Family-Oriented / Occasional Shopper",
            3: "Active / Frequent Buyer"
        }
        
        pred_val = int(prediction[0]) if isinstance(prediction, (list, np.ndarray)) else int(prediction)
        result_text = cluster_map.get(pred_val, f"Unknown Segment")
        logging.info(f"Prediction result: Cluster={pred_val} ({result_text})")
        
        # Add values for UI comparison
        context_data = {
            "request": request,
            "cluster": pred_val,
            "response": result_text,
            "input_income": income,
            "input_spent": total_spent,
            "input_purchases": total_purchases,
            "input_age": age,
            "input_children": children
        }
        
        return templates.TemplateResponse(request=request, name="result.html", context=context_data)


    except Exception as e:
        logging.error("Exception occurred in predict endpoint")
        err = CustomerException(e, sys)
        return {"error": str(err), "message": "Ensure all form fields are filled correctly."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)


