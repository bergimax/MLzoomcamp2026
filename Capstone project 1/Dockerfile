FROM python:3.12-slim

WORKDIR /app

# Installa le dipendenze
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia solo lo stretto necessario per il serving
COPY predict.py best_model_ai4i.pkl ./

EXPOSE 5000

# Compatibile sia con test locale (porta 5000) sia con Cloud Run / Render ($PORT)
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} predict:app"]