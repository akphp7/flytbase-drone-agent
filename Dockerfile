FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860

# shared libraries OpenCV loads at import time
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# named one by one, so a local .env or database never ends up in the image
COPY main.py agent.py db.py scenarios.json ./
COPY static ./static

# SQLite lives in /data: mount a volume there to keep it. Hugging Face runs the container as UID 1000,
# which therefore owns both directories. There is no USER line, so a root-owned disk stays writable.
RUN mkdir -p /data && chown -R 1000:1000 /data /app

# Hugging Face Spaces uses the default PORT=7860; Render sets its own
EXPOSE 7860 8000

# one worker: a second would mark the first one's runs as interrupted when it boots
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
