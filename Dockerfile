# Образ API: python:3.10-slim + libgomp1 (нужен для HistGradientBoosting из scikit-learn)
FROM python:3.10-slim

# libgomp1 — рантайм OpenMP, без него sklearn падает с ImportError при загрузке HGB
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала зависимости — кэш слоёв переиспользуется при изменении кода
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app app
COPY src src
COPY models/baseline.joblib models/
COPY models/baseline_meta.json models/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
