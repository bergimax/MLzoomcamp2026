# Deploy su Render.com

Live: **https://predictive-maintenance-y650.onrender.com**

Il servizio è deployato come **Web Service Docker** (usa il `Dockerfile` nella root del repo).

## Prerequisiti
- Repository su GitHub (o GitLab) con questi file nella root: `Dockerfile`, `requirements.txt`, `predict.py`, `best_model_ai4i.pkl`
  (il `.pkl` deve essere committato, il Dockerfile lo copia nell'immagine).
- Account su [render.com](https://render.com) collegato a GitHub.

## Passi
1. Dashboard Render → **New +** → **Web Service**.
2. **Build and deploy from a Git repository** → seleziona il repo.
3. Imposta:
   | Campo | Valore |
   |---|---|
   | Name | `predictive-maintenance` (determina l'URL `*.onrender.com`) |
   | Language / Runtime | **Docker** |
   | Branch | `main` |
   | Root Directory | cartella che contiene il `Dockerfile` (vuoto se è la root del repo) |
   | Instance Type | **Free** |
   | Start Command | lasciare vuoto (usa il `CMD` del Dockerfile) |
4. **Create Web Service**. Render builda l'immagine e avvia il container.
5. Non serve configurare la porta: il `CMD` fa `gunicorn --bind 0.0.0.0:${PORT:-5000}` e Render inietta `$PORT`.
6. Quando lo stato è **Live**, verifica:
   ```bash
   curl https://<nome>.onrender.com/
   ```
7. Ogni `git push` sul branch fa ripartire automaticamente il deploy (Auto-Deploy).

## Note sul piano Free
- Dopo ~15 minuti di inattività il servizio va in sleep: la **prima richiesta impiega 20-60 s** (cold start), le successive sono immediate.
- Per puntare `test_service.py` al servizio cloud, cambia `URL` con `https://<nome>.onrender.com/predict`.

## Troubleshooting
- **Build fallita su `COPY best_model_ai4i.pkl`**: il file non è nel repo (controlla `.gitignore`).
- **Errori di unpickle**: la versione di scikit-learn/xgboost in `requirements.txt` deve coincidere con quella usata in `train.py`.
- **502 / timeout al primo accesso**: attendere il cold start e riprovare.

## Test effettuati sul deploy (15/12/2026)

| # | Test | Risultato | Screenshot |
|---|---|---|---|
| 1 | `GET /` health check | 200, `{"modello":"XGBoost (Tuned)","soglia":0.85,"status":"online"}` | [01](screenshots/01_health_check.jpg) |
| 2 | `POST /predict` sovraccarico/usura alta | 200, `GUASTO`, p=0.9993 | [02](screenshots/02_predict_guasto.jpg) |
| 3 | `POST /predict` macchina normale | 200, `OK`, p=0.0009 | [03](screenshots/03_predict_ok.jpg) |
| 4 | `POST /predict` payload incompleto | 400, `Campo mancante o non valido: 'Air temperature'` | [04](screenshots/04_predict_error_400.jpg) |
| 5 | `test_service.py` contro l'URL Render | entrambi i casi come atteso | [05](screenshots/05_test_service_output.txt) |

![Health check](screenshots/01_health_check.jpg)
![Predict GUASTO](screenshots/02_predict_guasto.jpg)
![Predict OK](screenshots/03_predict_ok.jpg)
![Errore 400](screenshots/04_predict_error_400.jpg)
