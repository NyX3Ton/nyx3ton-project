# Lightweight app image. llama.cpp runs separately and serves model requests over HTTP.

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7861

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# Compose supplies .env at runtime.
COPY app.py ./

# Generated Excel reports land here; mount a volume to persist them on the host.
RUN mkdir -p /app/Outputs

EXPOSE 7861

CMD ["python", "app.py"]
