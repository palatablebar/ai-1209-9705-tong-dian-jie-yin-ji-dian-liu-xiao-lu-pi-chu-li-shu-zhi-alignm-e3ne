FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CATHODE_DB_PATH=/data/cathode_eff.db

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "cathode_eff_batch.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
