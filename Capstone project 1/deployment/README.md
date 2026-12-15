# Deploy on Render.com

Live: **https://predictive-maintenance-y650.onrender.com**

The service is deployed as a **Docker Web Service** (it uses the `Dockerfile` in the repo root).

## Prerequisites
- A GitHub (or GitLab) repository with these files in the root: `Dockerfile`, `requirements.txt`, `predict.py`, `best_model_ai4i.pkl`
  (the `.pkl` must be committed, because the Dockerfile copies it into the image).
- A [render.com](https://render.com) account connected to GitHub.

## Steps
1. Render dashboard → **New +** → **Web Service**.
2. **Build and deploy from a Git repository** → select the repo.
3. Set:
   | Field | Value |
   |---|---|
   | Name | `predictive-maintenance` (determines the `*.onrender.com` URL) |
   | Language / Runtime | **Docker** |
   | Branch | `main` |
   | Root Directory | folder containing the `Dockerfile` (empty if it is the repo root) |
   | Instance Type | **Free** |
   | Start Command | leave empty (uses the Dockerfile `CMD`) |
4. **Create Web Service**. Render builds the image and starts the container.
5. No port configuration needed: the `CMD` runs `gunicorn --bind 0.0.0.0:${PORT:-5000}` and Render injects `$PORT`.
6. When the status is **Live**, verify:
   ```bash
   curl https://<name>.onrender.com/
   ```
7. Every `git push` to the branch triggers a new deploy automatically (Auto-Deploy).

## Notes on the Free plan
- After ~15 minutes of inactivity the service goes to sleep: the **first request takes 20-60 s** (cold start), later ones are immediate.
- To point `test_service.py` at the cloud service, change `URL` to `https://<name>.onrender.com/predict`.

## Troubleshooting
- **Build fails on `COPY best_model_ai4i.pkl`**: the file is not in the repo (check `.gitignore`).
- **Unpickle errors**: the scikit-learn/xgboost versions in `requirements.txt` must match those used by `train.py`.
- **502 / timeout on first access**: wait for the cold start and retry.

## Tests run on the deployment (2026-12-15)

| # | Test | Result | Screenshot |
|---|---|---|---|
| 1 | `GET /` health check | 200, `{"modello":"XGBoost (Tuned)","soglia":0.85,"status":"online"}` | [01](screenshots/01_health_check.jpg) |
| 2 | `POST /predict` high overstrain/wear | 200, `GUASTO`, p=0.9993 | [02](screenshots/02_predict_guasto.jpg) |
| 3 | `POST /predict` normal machine | 200, `OK`, p=0.0009 | [03](screenshots/03_predict_ok.jpg) |
| 4 | `POST /predict` incomplete payload | 400, `Campo mancante o non valido: 'Air temperature'` | [04](screenshots/04_predict_error_400.jpg) |
| 5 | `test_service.py` against the Render URL | both cases as expected | [05](screenshots/05_test_service_output.txt) |

Note: the API's JSON keys and messages (`predizione`, `stato`, `GUASTO`, `Campo mancante...`) are in Italian, as returned by the service.

![Health check](screenshots/01_health_check.jpg)
![Predict GUASTO](screenshots/02_predict_guasto.jpg)
![Predict OK](screenshots/03_predict_ok.jpg)
![Error 400](screenshots/04_predict_error_400.jpg)
