# High-Level Design (HLD)
## Customer Categorizer & Segmentation System

### 1. System Overview
The Customer Categorizer is an end-to-end Machine Learning pipeline and web application designed to automatically segment customers based on demographic and spending data. It consists of two major components:
1. **The ML Training Pipeline**: Processes raw data, applies PCA and KMeans for segmentation, and trains a CatBoost classifier on the resulting clusters.
2. **The FastAPI Web Server**: Serves the trained model via a responsive UI and REST API.

---

### 2. High-Level Architecture

```mermaid
graph TD
    A[Raw Data CSV] -->|Offline Training| B(ML Pipeline src/)
    B --> C{Data Preprocessing}
    C --> D{PCA & KMeans Clustering}
    D --> E[Model Training - CatBoost on Clusters]
    E -->|Saves Artifacts| F[(Models/Artifacts .pkl)]
    
    U[User / Marketer] -->|HTTP POST| G(FastAPI Web Portal)
    G -->|Loads| F
    G -->|Segment Prediction| U
```

### 3. Data Flow Architecture

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant FastAPI_Backend
    participant ML_Model
    
    User->>Frontend: Fills in Demographics & Spending
    Frontend->>FastAPI_Backend: POST /predict (Form Data)
    FastAPI_Backend->>FastAPI_Backend: Reconstructs 21 Features
    FastAPI_Backend->>FastAPI_Backend: Scales Data (StandardScaler)
    FastAPI_Backend->>ML_Model: Sends Scaled Vector
    ML_Model-->>FastAPI_Backend: Returns Prediction (Cluster 0, 1, 2, or 3)
    FastAPI_Backend-->>Frontend: Renders result.html
    Frontend-->>User: Displays Behavior Profile (e.g., Premium Customer)
```

### 4. Technology Stack Selection Justification
- **FastAPI**: Chosen over Flask for its high performance (ASGI), automatic swagger documentation, and built-in type validation.
- **CatBoost**: Chosen over Random Forest or XGBoost because it natively handles categorical features efficiently and avoids overfitting on moderate-sized datasets.
- **Docker**: Selected to ensure the application is completely environment-agnostic, solving the "it works on my machine" problem.

### 5. Deployment Strategy
The application is containerized using Docker. The deployment strategy involves:
1. Building the Docker image containing the code and model artifacts.
2. Exposing port `8000`.
3. Running the container using Uvicorn as the ASGI server.
