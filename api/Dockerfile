# Same Python minor version (3.13) and the SAME pinned requirements.txt as training,
# so the skops-saved models load with identical Python / scikit-learn / skops versions.
# Build context: the repo root (see docker-compose.yml).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# src/ = shared code (config, prepare_X, explain_utils, mlflow_utils); api/ = the service
COPY src/ src/
COPY api/ api/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
