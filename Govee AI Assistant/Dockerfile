# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Govee AI Assistant — GPU image for unsloth/Qwen4-35B-A3B
#
# Requirements on the HOST (not inside the container):
#   • NVIDIA driver >= 560.28  (minimum for CUDA 12.6 runtime)
#     Check: nvidia-smi | grep "Driver Version"
#   • NVIDIA Container Toolkit  https://docs.nvidia.com/datacenter/cloud-native/
#
# WHY CUDA 12.6 (not 12.4):
#   requirements-agent.txt pins torch>=2.7. PyTorch's cu124 wheel index only
#   carries torch up to 2.6.0. Torch 2.7+ is built against CUDA 12.6, so we
#   use the cu126 wheel index and the matching CUDA 12.6 base image.
#
# Build:  docker compose build
# Run:    docker compose up
#
# First run downloads approximately 70 GB of model weights into the hf_cache volume.
# Subsequent runs reuse the cache — startup takes ~30 s instead of ~20 min.
# ---------------------------------------------------------------------------

FROM ghcr.io/ggml-org/llama.cpp:server-cuda-b12973 AS llama_runtime

FROM nvidia/cuda:12.6.1-cudnn-devel-ubuntu22.04

# ── Environment ────────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    GOVEE_LLM_MODEL=unsloth/Qwen4-35B-A3B \
    QUANTIZE_BITS=4

# ── System packages ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        git \
        curl \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --upgrade pip \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

COPY --from=llama_runtime /app/ /opt/llama/
ENV PATH="/opt/llama:${PATH}"
ENV LD_LIBRARY_PATH="/opt/llama:${LD_LIBRARY_PATH}"
RUN llama-server --version

WORKDIR /app

# ── Python dependencies ────────────────────────────────────────────────────
# Phase 1: torch + torchvision from the pytorch cu126 index, versions frozen
# into a constraints file so nothing downgrades them to a CPU-only wheel later
# (which would cause "operator torchvision::nms does not exist").
RUN pip install \
        torch \
        torchvision \
        --index-url https://download.pytorch.org/whl/cu126 \
    && pip freeze | grep -E "^(torch|torchvision)==" > /tmp/torch-pins.txt \
    && echo "=== pinned torch versions ===" && cat /tmp/torch-pins.txt

# bitsandbytes + accelerate (for 4/8-bit quantization), constrained
RUN pip install \
        "bitsandbytes>=0.43.0" \
        "accelerate>=0.30.0" \
        -c /tmp/torch-pins.txt

COPY requirements.txt requirements-agent.txt requirements-app.txt ./
RUN pip install \
        -r requirements-app.txt \
        -c /tmp/torch-pins.txt \
        --extra-index-url https://download.pytorch.org/whl/cu126

# Verify CUDA wheels and Qwen4 support at build time.
RUN python -c "import torch, torchvision; from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES as m; print('torch', torch.__version__, '| torchvision', torchvision.__version__); assert '+cu' in torch.__version__, 'ERROR: CPU-only torch installed (%s)' % torch.__version__; assert 'qwen4_moe' in m, 'ERROR: transformers does not recognize qwen4_moe'; print('OK: CUDA torch + qwen4_moe support confirmed')"

# ── Application code ────────────────────────────────────────────────────────
COPY . .
RUN mkdir -p /app/.cache/huggingface

# ── Runtime ─────────────────────────────────────────────────────────────────
EXPOSE 7860

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=180s \
    --retries=5 \
    CMD curl -sf http://localhost:7860/ > /dev/null || exit 1

CMD ["python", "app.py"]
