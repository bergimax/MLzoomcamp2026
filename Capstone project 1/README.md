# Industrial Predictive Maintenance (AI4I 2020)

## 1. Problem Description

### Business Context & Motivation
In modern manufacturing and Industry 4.0 environments, unplanned machine downtime is one of the primary drivers of operational loss. When a critical piece of equipment—such as an industrial milling machine—fails unexpectedly, companies face cascading costs: emergency repairs, scrapped materials, halted production lines, missed delivery deadlines, and potential operator safety hazards.

Traditional maintenance strategies have clear trade-offs:
- **Reactive Maintenance (Run-to-Failure):** Equipment is repaired only after it breaks down, causing maximum downtime and repair costs.
- **Preventive Maintenance (Time-Based):** Parts are replaced on a fixed schedule regardless of actual wear, wasting money on healthy components.

**Predictive Maintenance (PdM)** solves this by using real-time sensor telemetry and Machine Learning to estimate the probability of an imminent failure, allowing maintenance teams to intervene *just in time*.

### The Dataset
This project uses the **AI4I 2020 Predictive Maintenance Dataset**, a realistic synthetic dataset modeled after industrial milling machines:
- **Official Source (UCI Machine Learning Repository):** [AI4I 2020 Predictive Maintenance Dataset (ID 601)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Alternative Mirror (Kaggle):** [Predictive Maintenance Dataset (AI4I 2020)](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)

The dataset contains **10,000 observations** and **14 columns**:
- **Input Features:** Product quality variant (`Type`: `L`, `M`, `H`), Air Temperature `[K]`, Process Temperature `[K]`, Rotational Speed `[rpm]`, Torque `[Nm]`, and Tool Wear `[min]`.
- **Target Variable:** `Machine failure` (binary: `0` = normal operation, `1` = failure).
- **Excluded Columns (Data Leakage Prevention):** `UDI`, `Product ID`, and the five specific failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are strictly dropped before training because `Machine failure` is directly derived from them.

### ML Approach & Feature Engineering
This is a **Supervised Binary Classification** problem with severe class imbalance (**3.39% failures**). Because accuracy is misleading on imbalanced data, models are evaluated using **PR-AUC**, **Recall**, **Precision**, and **F1-score**, with class weighting and decision threshold optimization.

To capture non-linear physical interactions, three domain-specific features are engineered:
- `Temp_diff`: Process Temperature minus Air Temperature (heat dissipation indicator).
- `Power`: Mechanical power approximated as `Torque * (Rotational speed * 2 * pi / 60)`.
- `Overstrain`: Cumulative mechanical stress approximated as `Tool wear * Torque`.

### How the Solution Is Used
The final tuned **XGBoost** model is served as a containerized **Flask REST API**. An IoT gateway or factory monitoring dashboard sends live sensor readings as a JSON payload to the `/predict` endpoint. The service computes the physical features on the fly, runs inference, applies the F1-optimized threshold, and returns an actionable alert (`OK` vs `GUASTO`) along with the failure probability.

---

## 2. Repository Structure

```text
.
├── data/
│   └── ai4i2020.csv          # Committed dataset for full offline reproducibility
├── notebook.ipynb            # Full EDA, visualizations, feature engineering, model comparison and GridSearchCV tuning
├── train.py                  # Standalone script that trains the tuned XGBoost model and saves best_model_ai4i.pkl
├── predict.py                # Flask REST API serving predictions at /predict and health check at /
├── test_service.py           # Test script sending sample normal and high-risk payloads to the API
├── best_model_ai4i.pkl       # Serialized model package (model, optimal threshold, feature order)
├── requirements.txt          # Dependencies for training and the API (used by Docker)
├── requirements-notebook.txt # requirements.txt + extras for the notebook (torch, seaborn, jupyter)
├── Dockerfile                # Container definition for local and cloud deployment
├── deployment/               # Render.com deploy guide + screenshots of live tests
└── README.md                 # Project documentation
```

---

## 3. Environment & Dependency Setup

To run the project locally in an isolated virtual environment:

### 1. Create and activate a virtual environment
**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

To also run the notebook (adds PyTorch, matplotlib, seaborn, Jupyter):
```bash
pip install -r requirements-notebook.txt
```

---

## 4. Running the Project Step-by-Step

### Step A: Explore the Notebook (EDA & Tuning)
Open `notebook.ipynb` in Jupyter or VS Code (`jupyter notebook`) to inspect:
- Target imbalance and sensor distributions (`matplotlib` / `seaborn`)
- Feature engineering and stratified 80/20 train/test split
- Comparison of **Logistic Regression**, **XGBoost**, and **MLP (Neural Network)**
- Hyperparameter tuning via `GridSearchCV` with 5-fold `StratifiedKFold`
- Threshold optimization for F1-score

### Step B: Train and Save the Final Model
Run the standalone training script:
```bash
python train.py
```
This script loads `data/ai4i2020.csv` (automatically downloading it from UCI if missing), performs feature engineering and hyperparameter tuning, selects the F1-optimal decision threshold on a held-out validation set (the test set is used only for the final metrics, ~64/16/20 train/validation/test split), prints test metrics, and saves `best_model_ai4i.pkl`.

### Step C: Run the Web Service Locally
Start the Flask API:
```bash
python predict.py
```
*(Or with Gunicorn on Linux/macOS: `gunicorn --bind 0.0.0.0:5000 predict:app`)*

### Step D: Test the API
In a **second terminal** (with the virtual environment active), run the automated test script:
```bash
python test_service.py
```

Or send a manual `curl` request:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Type": "L",
    "Air temperature": 300.5,
    "Process temperature": 309.2,
    "Rotational speed": 1320,
    "Torque": 65.5,
    "Tool wear": 215
  }'
```

Expected JSON response:
```json
{
  "predizione": 1,
  "probabilita_guasto": 0.9993,
  "soglia_usata": 0.85,
  "stato": "GUASTO"
}
```

---

## 5. Containerization with Docker

### Build the Docker image
```bash
docker build -t predictive-maintenance-api .
```

### Run the container locally
```bash
docker run -it --rm -p 5000:5000 predictive-maintenance-api
```

Once running, verify the service by opening `http://127.0.0.1:5000/` in your browser or running `python test_service.py`.

---

## 6. Cloud Deployment (Render.com)

The service is live at: **https://predictive-maintenance-y650.onrender.com**

> Free plan: after a period of inactivity, the first request can take 20-60 s (cold start).

```bash
# Health check
curl https://predictive-maintenance-y650.onrender.com/

# Prediction
curl -X POST https://predictive-maintenance-y650.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"Type":"L","Air temperature":300.5,"Process temperature":309.2,"Rotational speed":1320,"Torque":65.5,"Tool wear":215}'
```

Step-by-step deployment guide: [`deployment/README.md`](deployment/README.md).

### Screenshots of tests on the live service

| Health check (`GET /`) | At-risk machine → `GUASTO` (failure) |
|---|---|
| ![health](deployment/screenshots/01_health_check.jpg) | ![guasto](deployment/screenshots/02_predict_guasto.jpg) |

| Normal machine → `OK` | Incomplete payload → HTTP 400 |
|---|---|
| ![ok](deployment/screenshots/03_predict_ok.jpg) | ![errore](deployment/screenshots/04_predict_error_400.jpg) |

Output of `test_service.py` pointed at the Render URL: [`deployment/screenshots/05_test_service_output.txt`](deployment/screenshots/05_test_service_output.txt).
