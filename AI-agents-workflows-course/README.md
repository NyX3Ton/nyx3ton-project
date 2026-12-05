# Agentic AI Weather Pipeline

Turn a plain-language forecast request into a formatted Excel workbook. This course demo uses four agents to interpret the request, fetch weather from Open-Meteo, build the report, and optionally deliver it by email. The Gradio interface shows what each step did and how long it took.

[Quick start](#quick-start) · [Qwen4 setup](#run-qwen4-locally) · [Email delivery](#email-delivery) · [Configuration](#configuration) · [Troubleshooting](#troubleshooting)

## What changed

- **Qwen4 on Windows and Docker.** The app now uses llama.cpp to serve Unsloth Qwen4-35B-A3B as its preferred local model. Both setups use the same 4-bit GGUF build. Qwen4 assists with location extraction. The app reads forecast length from the prompt and gets forecast values from Open-Meteo.
- **Optional NVIDIA acceleration in Docker.** The new [CUDA Compose override](docker-compose.cuda.yml) gives the llama.cpp container access to the GPU. It requires the model server to be healthy before starting the weather app.
- **Clearer fallback and shared dependencies.** Startup reports the selected backend and why a model could not be used. Automatic selection checks llama.cpp first, then any configured Transformers CUDA or OpenVINO backend, then uses rule-based parsing. Native Windows and Docker install the same [core Python dependencies](requirements.txt).
- **Email requires explicit opt-in.** Sending requires both a checked box and a valid recipient in the form. Clearing a pre-filled address skips delivery while still generating the workbook.

## Quick start

Run commands from the directory containing [`app.py`](app.py). Forecasts require access to Open-Meteo's public API. The basic workflow runs with rule-based parsing and needs no GPU, model download, or API key. [Open-Meteo](https://open-meteo.com/)

### Docker

```shell
docker compose up --build -d
```

Open [the weather app](http://localhost:7861). Use Docker Compose 2.24 or newer for the optional `.env` file. [Docker Compose environment file reference](https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/)

### Native Windows

Use Python 3.10 or newer. From PowerShell, create a virtual environment and start Gradio.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [the weather app](http://127.0.0.1:7861). To customize the app or enable SMTP, copy [`.env.example`](.env.example) to `.env` and edit the relevant values.

### Create a report

1. Enter **Prepare a 3-day weather report for Bratislava.** Use **Location override** to select a city directly and bypass model-based location extraction.
2. Keep the **Send email to the recipient above** checkbox unchecked for a report-only run.
3. Select **Run agent pipeline**, review the matched location and daily forecast, then download the workbook.

The app defaults to three days when the prompt omits a number. The pipeline result shows the chosen backend, requested forecast length, and email status.

## Run Qwen4 locally

The model is `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`. Its two weight files total **35.2 GB**. llama.cpp downloads both on first launch, and the runtime needs additional memory for inference. The app expects the server to expose the alias `unsloth/Qwen4-35B-A3B`. [Unsloth model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Weight files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)

### Windows model server

Use llama.cpp build **b12973 or newer**. For a standard Windows installation, run `winget install llama.cpp`, then open a new PowerShell window. For NVIDIA CUDA, extract the `llama-b12973-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` archives from the same release into one directory. Run `.\llama-server.exe --list-devices` there to check GPU visibility. [llama.cpp release assets](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)

Start the model server. With the NVIDIA archives, run the same command using `.\llama-server.exe` in place of `llama serve`.

```powershell
llama serve -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M `
  --alias unsloth/Qwen4-35B-A3B --host 127.0.0.1 --port 8080 `
  --ctx-size 4096 --reasoning off --no-mmproj `
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
```

When the server is ready, run `.\.venv\Scripts\python.exe app.py` from the project directory in a second window. If Gradio was already running, restart it so it can select Qwen4. The **Runtime status** should show `llama.cpp model ready: unsloth/Qwen4-35B-A3B`.

### Docker model server

Choose the command for your hardware. The CPU profile runs llama.cpp in a separate container, and the NVIDIA override uses the CUDA-enabled image. Both images pin llama.cpp build b12973. The NVIDIA option requires Compose 2.30 or newer. On Windows, use Docker Desktop with the WSL 2 backend for GPU passthrough. [Docker Desktop GPU support](https://docs.docker.com/desktop/features/gpu/) · [Compose service reference](https://docs.docker.com/reference/compose-file/services/#gpus)

```shell
# CPU
docker compose --profile local-model up --build -d

# NVIDIA CUDA
docker compose -f docker-compose.yml -f docker-compose.cuda.yml --profile local-model up --build -d
```

The weight files are cached in the `llama-models` volume. Reports are saved to `./Outputs` on the host. To inspect startup, run the following command and include the same `-f` options when using CUDA. If a download is interrupted, rerun the startup command with the existing cache volume.

```shell
docker compose --profile local-model logs -f llama-server
```

On a 12 GB GPU, the 35.2 GB quantization also uses system memory and disk-backed weights. The app container installs the core Python packages and sends requests to llama.cpp over HTTP. Qwen4 acceleration happens in the model server. [Unsloth llama.cpp guide](https://unsloth.ai/docs/models/qwen4#run-qwen4-in-llama-cpp)

Check CUDA device visibility with this command.

```shell
docker compose -f docker-compose.yml -f docker-compose.cuda.yml --profile local-model run --rm --no-deps llama-server --list-devices
```

If you started the weather app before the model became available, restart the weather app and check **Runtime status**. To stop the stack, use `docker compose --profile local-model down` with the same `-f` options used at startup.

## How the pipeline works

```mermaid
flowchart LR
    A["Forecast request"] --> B["Prompt Agent"]
    B --> C["Weather Agent"]
    C --> D["Excel Report Agent"]
    D --> E["Downloadable workbook"]
    D --> F["Email Agent"]
    F --> G["Optional SMTP delivery"]
```

| Agent | Responsibility |
| --- | --- |
| Prompt Agent | Extracts the city and forecast length. A local model can assist with the city, and the location override takes precedence. |
| Weather Agent | Geocodes the city and retrieves current conditions and daily forecast data from Open-Meteo. |
| Excel Report Agent | Writes a formatted workbook with a summary, forecast table, and the trace collected before the workbook is saved. |
| Email Agent | Checks the form opt-in and recipient addresses, then attaches the workbook to an email when delivery is enabled. |

The Gradio trace shows actions, status, and elapsed time through the email step. The Excel file is saved as `Outputs/weather_report_<Location>_<YYYYMMDD_HHMMSS>.xlsx` and contains the **Summary**, **Daily forecast**, and **Agent trace** sheets.

## Email delivery

For a report-only run, leave the checkbox unchecked or keep the recipient field empty. If `PREDEFINED_RECIPIENT` pre-fills the field, clearing it skips email even with the checkbox checked.

To send the workbook, configure SMTP, enter one or more valid addresses in the form, and check **Send email to the recipient above**. Separate multiple addresses with commas, semicolons, or newlines. The pipeline result reports whether delivery was skipped, succeeded, or failed.

Set `SMTP_HOST` and `SMTP_FROM` to enable delivery. If `SMTP_FROM` is unset, it defaults to `SMTP_USER`. The app logs in only when both `SMTP_USER` and `SMTP_PASSWORD` are set. STARTTLS on port 587 is the default. Keep SMTP credentials in your local `.env`.

## Configuration

Copy [`.env.example`](.env.example) to `.env` when you need overrides. Compose loads the file at runtime. Start in `auto` mode for automatic backend selection, or choose `llamacpp`, `cuda`, `openvino`, or `rule` explicitly. Use `REASONER_BACKEND=rule` for a predictable rule-based demo that skips model checks.

| Variable | Purpose | Default |
| --- | --- | --- |
| `REASONER_BACKEND` | Select the reasoning backend at startup | `auto` |
| `LLAMA_BASE_URL` | llama.cpp server URL on native Windows | `http://127.0.0.1:8080` |
| `DOCKER_LLAMA_BASE_URL` | llama.cpp server URL from the app container | `http://llama-server:8080` |
| `LLAMA_HF_MODEL` | GGUF model tag downloaded by the Compose model service | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` |
| `CUDA_MODEL_ID`, `CUDA_DEVICE`, `CUDA_QUANTIZATION` | Optional Transformers model, Torch device, and precision | Empty model, `cuda:0`, `auto` |
| `OPENVINO_MODEL_DIR`, `OPENVINO_MODEL_ID`, `OPENVINO_DEVICE`, `OPENVINO_WEIGHT_FORMAT` | Optional IR directory or model ID, device, and export format | Empty model settings, `CPU`, `int8` |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURITY` | Mail server, port, and transport mode | Empty host, `587`, `starttls` |
| `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | SMTP login and sender address | Empty login. If `SMTP_FROM` is unset, the sender defaults to `SMTP_USER`. |
| `PREDEFINED_RECIPIENT` | Optional address pre-filled in the form | Empty |
| `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT` | Native app bind address and port | `127.0.0.1`, `7861`. Compose binds to `0.0.0.0:7861` inside the container. |

### Optional Transformers CUDA and OpenVINO backends

- **Transformers CUDA** needs a compatible model in `CUDA_MODEL_ID`, a CUDA-enabled PyTorch build, and Transformers in the environment running `app.py`. With bitsandbytes and Accelerate available, `CUDA_QUANTIZATION=auto` can use 4-bit loading. [PyTorch installation selector](https://pytorch.org/get-started/locally/)
- **OpenVINO** needs `optimum-intel[openvino]` and either `OPENVINO_MODEL_DIR` or `OPENVINO_MODEL_ID`. Install it in a dedicated environment and run `pip check` so conflicting Transformers versions are caught. For example, Optimum Intel 1.27.0 requires Transformers 4.45 through 4.57. [Optimum Intel 1.27.0 requirements](https://github.com/huggingface/optimum-intel/blob/v1.27.0/setup.py)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `docker-compose.cuda.yml` is missing | Run Compose from the updated project directory containing [the main Compose file](docker-compose.yml) and [the CUDA override](docker-compose.cuda.yml). |
| Gradio shows rule-based mode | Check that llama.cpp finished loading. Use the Qwen4 alias above, verify the server URL, and restart the weather app if it started before the model. |
| Model download or startup stalls | Check the model-server logs and available disk and system memory. After an interrupted download, retry startup with the existing cache volume. |
| PyTorch is missing | This message belongs to the optional Transformers CUDA backend. For Qwen4, check the llama.cpp service and its CUDA image. For a Transformers model, verify PyTorch in the app's Python environment. |
| Location was not detected | Name the city explicitly in the prompt or use **Location override**. |
| Report generated but no email arrived | Check **Email status** in the pipeline result. Confirm the checkbox, recipient field, and SMTP settings. |
| Port 7861 is in use | Set a different `GRADIO_SERVER_PORT` for native Windows. With Docker, edit the host port in the Compose `ports` mapping. |

## Verification

- Native Windows and Docker smoke tests covered startup, rule-based fallback, and Excel report generation.
- The Docker CUDA setup ran the full Qwen4 model on an NVIDIA GeForce RTX 4070 SUPER and extracted a city from a test prompt.
- Simulated SMTP checks verified that an unchecked box or an empty recipient skips email even when a default recipient is configured.

## Project files

| Path | Purpose |
| --- | --- |
| [`app.py`](app.py) | Agents, model backends, and Gradio interface |
| [`requirements.txt`](requirements.txt) | Shared core Python dependencies |
| [`Dockerfile`](Dockerfile) | Lightweight weather app image |
| [`docker-compose.yml`](docker-compose.yml) | Weather app and optional local model service |
| [`docker-compose.cuda.yml`](docker-compose.cuda.yml) | NVIDIA GPU override and required model health check |
| [`.env.example`](.env.example) | Shareable configuration template |
| [`Legacy training/`](Legacy%20training/) | Earlier course notebooks and scripts |

Commit the example configuration for GitLab and keep local credentials and generated reports out of version control. Forecast data comes from Open-Meteo, and the downloadable model is distributed under its own license. [Open-Meteo](https://open-meteo.com/) · [Unsloth model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
