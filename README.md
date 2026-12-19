# Pixildar Local AI Stack (`local-ai`)

Self-hosted multimodal AI stack for **Raspberry Pi 4 (8 GB, ARM64)** following Local-First and Docker reproducibility conventions.

Serves **three consumers** from a single isolated inference layer (`ai-internal` network):
1. **Web chatbot (`ai-webui`, Open WebUI `:slim`)** — Gemini-like UI (Canvas/Artifacts, Vision, RAG/PDF, SearXNG web search, voice STT, Authelia OIDC 2FA) + cloud slot for **`gemini-4-helium`**.
2. **`EatAss` & `PayAss` backends** — OpenAI-compatible `/v1/chat/completions` with strict `json_schema` (GBNF grammar) and multimodal `image_url`.
3. **Future call/voice transcription utility** — reusable OpenAI-compatible STT endpoint (`http://ai-whisper:8000/v1/audio/transcriptions`) paired with `http://ai-inference:8080/v1/chat/completions`.

## Architecture & Ports

| Service | Container | Network(s) | Host Port | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`ai-inference`** | `ai-inference` | `ai-internal` | — | `llama-swap` + `llama-server` ARM64 (`--parallel 1`, KV `q8_0`, TTL `300s` auto-unload) |
| **`ai-webui`** | `ai-webui` | `nginx-proxy`, `ai-internal` | `3080:8080` | Open WebUI (`:slim`), `https://ai.pixildar.it:9443`, LAN `https://raspberrypi.local:8448`, HTTP `http://raspberrypi.local:3080` |
| **`ai-searxng`** | `ai-searxng` | `ai-internal` | — | Private metasearch engine (JSON enabled) |
| **`ai-whisper`** | `ai-whisper` | `ai-internal` | — | Optional profile `whisper`: `speaches` / `faster-whisper` (`int8`, TTL `120s`) |

## Model Profiles & Live RPi 4 Benchmarks

Measured directly on **Raspberry Pi 4 Model B Rev 1.5 (8 GB, Cortex-A72 @ 1.8 GHz)** with `chat_template_kwargs: {"enable_thinking": false}`:

| Model ID | Quant | Disk | Text (`pp` / `tg`) | PayAss JSON | Vision OCR (640×380 label) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`gemma-4-e2b`** *(Winner on RPi 4)* | `Q4_K_M` + `mmproj-F16` | ~3.8 GB | **`26.3s`** (`6.4` / **`2.14 t/s`**) | **`True` / `62.4s`** (`1.97 t/s`) | **100% exact / `101.4s`** (`pp=2.7`, `tg=1.95`) | Best speed + native RU sarcasm; pass `enable_thinking: false` for fast replies/JSON |
| **`qwen3.5-2b`** | `Q4_K_M` + `mmproj-F16` | ~1.8 GB | `49.7s` (`6.5` / `2.30 t/s`) | `True` / `73.0s` (`2.13 t/s`) | **100% exact / `188.7s`** (`pp=2.2`, `tg=1.43`) | Smallest RAM footprint, slightly awkward RU style |
| **`qwen3.5-4b`** | `Q4_K_M` + `mmproj-F16` | ~3.2 GB | `110.0s` (`2.4` / `1.06 t/s`) | `True` / `148.0s` (`1.04 t/s`) | **100% exact / `284.4s`** (`pp=1.4`, `tg=1.02`) | Strong RU sarcasm, 2.8× slower Vision than Gemma 4 E2B |
| **`embeddinggemma-300m`** | `Q8_0` | ~319 MB | `4.83s` cold load + embed | — | — | `dim=768`, separate `embed` group (never evicts active LLM) |
| **`Systran/faster-whisper-small`** | `int8` | ~926 MB | `40.05s` cold load + ~6s WAV | — | — | Exact EN transcript; reusable via `/v1/audio/transcriptions` |

At most **one LLM** is loaded in RAM at any time (`llm` swap group); idle RAM drops after `ttl: 300` (LLM) / `180` (embed) / `120` (Whisper). Baseline RAM with all 4 containers idle: ~0.9 GiB (`ai-inference` ~41 MiB, `ai-searxng` ~104 MiB, `ai-webui` ~314 MiB, `ai-whisper` ~461 MiB). Peak temperature during benchmarks: `56.9°C`, zero OOM.

> **Important for EatAss / PayAss & API callers:** Always pass `"chat_template_kwargs": {"enable_thinking": false}` when calling `qwen3.5-*` or `gemma-4-e2b` for structured JSON or fast replies; otherwise reasoning tokens consume `max_tokens` and leave `message.content` empty.

## Quick Start (Zero Host Pollution)

### 1. Create Docker networks and SSD directories
```bash
docker network create nginx-proxy 2>/dev/null || true
docker network create ai-internal 2>/dev/null || true
sudo mkdir -p /srv/local-ai/{models,open-webui,whisper}
sudo chown -R 1000:1000 /srv/local-ai
```

### 2. Generate secrets & `.env`
```bash
cp .env.example .env
chmod 600 .env
# Generate random hex secrets (run 4 times for WEBUI_SECRET_KEY, OAUTH_CLIENT_SECRET, LOCAL_AI_API_KEY, SEARXNG_SECRET)
docker exec nginx openssl rand -hex 32
# Generate Authelia PBKDF2 hash for OAUTH_CLIENT_SECRET
docker run --rm authelia/authelia:latest authelia crypto hash generate pbkdf2 --variant sha512 --password '<OAUTH_CLIENT_SECRET>'
```

### 3. Download models to SSD
```bash
./scripts/download_models.sh /srv/local-ai/models
```

### 4. Start stack & pre-download Whisper model
```bash
docker compose up -d
docker compose ps
# Pre-populate Whisper cache in /srv/local-ai/whisper/hub/ (one-time)
docker exec ai-whisper curl -fsS -X POST "http://127.0.0.1:8000/v1/models/Systran%2Ffaster-whisper-small"
```

### 5. Run benchmark inside `ai-internal`
```bash
docker run --rm --network ai-internal \
  -v "$PWD/scripts/benchmark.py:/bench/benchmark.py:ro" \
  -e LOCAL_AI_API_KEY="$LOCAL_AI_API_KEY" \
  -e PYTHONUNBUFFERED=1 \
  python:3.12-alpine python3 /bench/benchmark.py \
    --base-url http://ai-inference:8080/v1 \
    --whisper-url http://ai-whisper:8000/v1 \
    --models gemma-4-e2b,qwen3.5-2b,qwen3.5-4b
```

## Backups & External SSD Sync (`backup_rpi`)

All project files **AND model weights** (`/srv/local-ai/models/*.gguf` and `/srv/local-ai/whisper/`) are included in both nightly HDD backups and PortableSSD exFAT sync:
- `backup.conf`: `/srv/local-ai` in `SOURCE_MAP` (`excludes/local-ai.txt` excludes only `*.part`, `/open-webui/cache/`, and live `webui.db*`), `openwebui` in `SQLITE_TARGETS`, `local-ai` in `ACTIVE_STACK_PROJECTS`.
- `sync_to_ssd.sh`: incremental `rsync` for `models/` → `srv_local_ai_models/`, POSIX `.tar.zst` archive for `{open-webui,whisper}` → `srv_local_ai_data.tar.zst`.
- `restore_from_ssd.sh` & `restore.sh` & `stack.sh`: full restore support including `ai-internal` network creation.
