import atexit
import logging
import os
import shutil
import socket
import subprocess
import threading
import time

import requests

from . import config

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_process = None
_owned_url = None


def _ready(url, model_id):
    response = requests.get(f"{url}/v1/models", timeout=5)
    response.raise_for_status()
    return any(model["id"] == model_id for model in response.json()["data"])


def _stop():
    global _process, _owned_url
    if _process is not None and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _process.kill()
            _process.wait()
    _process = _owned_url = None


atexit.register(_stop)


def ensure_server(preferred_url, model_id):
    """Reuse the configured endpoint, or launch a private loopback server."""
    global _process, _owned_url
    with _lock:
        try:
            if _ready(preferred_url, model_id):
                return preferred_url
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            logger.info("Shared llama.cpp endpoint unavailable: %s", exc)

        if model_id != config.QWEN4_MODEL_ID:
            raise RuntimeError(f"No automatic GGUF launch configured for {model_id}")
        if _process is not None and _process.poll() is None:
            if _ready(_owned_url, model_id):
                return _owned_url
            raise RuntimeError("Govee's llama.cpp server no longer serves the expected alias")

        binary = shutil.which("llama-server")
        launcher = [binary] if binary else [shutil.which("llama"), "serve"]
        if not launcher[0]:
            raise RuntimeError("Install llama.cpp and put llama-server or llama on PATH")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        logger.info("Starting Govee's Qwen4 GGUF server at %s. First launch downloads the weights.", url)
        _process = subprocess.Popen(
            launcher + ["-hf", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                        "--alias", model_id, "--host", "127.0.0.1", "--port", str(port),
                        "--ctx-size", "4096", "--reasoning", "off", "--no-mmproj",
                        "--load-mode", "mmap", "--lazy-mode", "on",
                        "-ot", "per_layer_token_embd=CPU"],
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        _owned_url = url
        try:
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                if _process.poll() is not None:
                    raise RuntimeError(f"llama.cpp exited with code {_process.returncode}")
                try:
                    if _ready(url, model_id):
                        return url
                except requests.RequestException:
                    pass
                time.sleep(2)
            raise TimeoutError("Timed out waiting for the local Qwen4 download and load")
        except BaseException:
            _stop()
            raise
