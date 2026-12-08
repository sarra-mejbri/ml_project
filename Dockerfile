FROM python:3.10-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --default-timeout=1000 --retries 10 -r requirements-docker.txt
COPY app.py model_pipeline.py ./
COPY static/ ./static/
# Modèle (artefact MLflow) + scaler utilisé pour le prétraitement
COPY model.joblib preprocess.joblib ./
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
