import joblib
import os
from catboost import CatBoostClassifier

def train_best_model(X_train, y_train):
    """
    Trains the champion model (CatBoost) and saves it to the models directory.
    """
    os.makedirs("models", exist_ok=True)
    
    # Initializing CatBoost with optimized parameters
    model = CatBoostClassifier(
        iterations=300,
        depth=8,
        learning_rate=0.2,
        l2_leaf_reg=1,
        verbose=False,
        allow_writing_files=False,
        random_state=42
    )
    
    print("Training CatBoost Classifier...")
    model.fit(X_train, y_train)
    
    # Save the model artifact
    model_path = os.path.join("models", "model.pkl")
    joblib.dump(model, model_path)
    
    print(f"✅ Model saved to {model_path}")
    return model
