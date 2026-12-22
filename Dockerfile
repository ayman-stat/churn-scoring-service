# Scoring service only: numpy, pandas, FastAPI. No scikit-learn, no pickles.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[serve]" && useradd --create-home svc

COPY models/current/model.json /app/models/current/model.json
ENV CHURNSVC_MODEL=/app/models/current/model.json

USER svc
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "churnsvc.api:app", "--host", "0.0.0.0", "--port", "8000"]
