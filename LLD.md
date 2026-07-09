# Low-Level Design (LLD)
## Customer Categorizer & Segmentation System

### 1. Module Architecture & Code Structure

The project is highly modularized, separating concerns between training logic, web serving, and evaluation.

```mermaid
graph LR
    subgraph Core ML src/
        DP[data_preprocessing.py]
        SG[segmentation.py]
        MT[model_training.py]
        ME[model_evaluation.py]
    end
    
    subgraph Web App
        App[app/main.py]
        Tpl[Templates: index.html, result.html]
    end
    
    subgraph Testing
        TP[test_pipeline.py]
        TA[test_api.py]
    end
    
    DP --> SG
    SG --> MT
    MT --> ME
```

---

### 2. Detailed Module Specifications

#### 2.1 Data Preprocessing (`src/data_preprocessing.py`)
- **`preprocess_data(df)`**: 
  - **Inputs**: Raw pandas DataFrame.
  - **Logic**: Calculates `Age` from `Year_Birth`. Applies ordinal encoding to `Education`. Calculates `Family_Size` and aggregates spending into `Total_Spending`. Selects the final 21 necessary features.
  - **Outputs**: Cleaned DataFrame.
- **`apply_iqr_capping(df, features)`**: 
  - **Logic**: Implements Winsorization. Replaces values outside the 1.5 * IQR range with the upper/lower bounds.
- **`scale_features(df)`**: Applies StandardScaler.

#### 2.2 Segmentation (`src/segmentation.py`)
- **`perform_pca(df)`**: Reduces dimensions to 3 Principal Components.
- **`perform_clustering(df)`**: Applies KMeans (or other algorithms) to assign a `Cluster` (0, 1, 2, 3) to each customer.

#### 2.3 Model Training (`src/model_training.py`)
- **`train_best_model(X_train, y_train)`**:
  - Initializes `CatBoostClassifier` with optimized hyperparameters: `iterations=300`, `depth=8`, `learning_rate=0.2`, `l2_leaf_reg=1`.
  - Saves the resulting trained artifact to `models/model.pkl` via `joblib`.

#### 2.3 Exception Handling (`src/exception.py`)
- **`CustomerException`**: A custom wrapper around Python's base Exception. Uses `sys.exc_info()` to extract the exact file name and line number where the error occurred, providing highly granular debug traces.

---

### 3. API Endpoint Specifications (FastAPI)

#### **`POST /predict`**
- **Description**: Accepts user inputs from an HTML form, reconstructs the necessary feature space, applies scaling, and returns the prediction page.
- **Input Payload (Form-Data)**:
  - `income` (float): Annual income.
  - `age` (int): Customer's age.
  - `children` (int): Number of children.
  - `marital_status` (int): Binary marital status (1 for Married/Together, 0 for Single/Divorced/Widowed/Alone).
  - `total_spent` (float): Aggregate spending amount.
  - `total_purchases` (int): Total number of purchases made.
  - `education` (int): Ordinal encoded education level (0 = Basic, 1 = 2n Cycle, 2 = Graduation, 3 = Master, 4 = PhD).
- **Internal Logic**:
  - Maps the 7 inputs to the 21 features required by the pipeline.
  - Approximates secondary features (e.g., `Wines = total_spent * 0.5`) based on EDA correlation coefficients.
  - Ensures consistent purchase channel sum: `Web + Catalog + Store = Total Purchases`.
  - Loads `scaler.pkl` to normalize the array.
- **Output**: Returns `result.html` with a context variables rendering a custom glassmorphic dashboard detailing comparative averages, visual badges, and personalized marketing advice.

---

### 4. Testing Strategy (`pytest`)
- **Pipeline Tests**: Uses static dictionary mock data to ensure `data_preprocessing` correctly calculates derivations (like `Age`) and drops prohibited columns without needing the actual 20MB CSV dataset.
- **API Tests**: Uses FastAPI's `TestClient` to fire a mock `POST` request to `/predict` containing all parameters (including `marital_status`) ensuring a `200 OK` status and correct HTML rendering.

