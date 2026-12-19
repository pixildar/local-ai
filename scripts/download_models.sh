#!/usr/bin/env bash
# Download GGUF + mmproj models directly to /srv/local-ai/models (resumable).
# Usage: ./scripts/download_models.sh [/srv/local-ai/models]
set -euo pipefail

MODELS_DIR="${1:-/srv/local-ai/models}"
mkdir -p "${MODELS_DIR}"

download() {
    local url="$1"
    local dest="${MODELS_DIR}/$2"
    if [ -s "${dest}" ] && [ ! -f "${dest}.part" ]; then
        echo "[SKIP] ${dest} already exists ($(du -h "${dest}" | cut -f1))"
        return 0
    fi
    echo "[DOWN] $2 <- ${url}"
    curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "${dest}.part" "${url}"
    mv "${dest}.part" "${dest}"
    echo "[DONE] ${dest} ($(du -h "${dest}" | cut -f1))"
}

# 1. Primary VLM/LLM: Qwen3.5-4B (Q4_K_M + mmproj-F16) — EatAss/PayAss OCR + JSON + Chat
download "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf" "Qwen3.5-4B-Q4_K_M.gguf"
download "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf" "Qwen3.5-4B-mmproj-F16.gguf"

# 2. Fast VLM/LLM: Qwen3.5-2B (Q4_K_M + mmproj-F16) — Fast everyday chat (~2x faster on RPi 4)
download "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf" "Qwen3.5-2B-Q4_K_M.gguf"
download "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf" "Qwen3.5-2B-mmproj-F16.gguf"

# 3. 3rd Profile: Gemma 4 E2B IT (Q4_K_M + mmproj-F16) — Natural RU/IT/EN humor & multimodal A/B
download "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf" "gemma-4-E2B-it-Q4_K_M.gguf"
download "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf" "gemma-4-E2B-it-mmproj-F16.gguf"

# 4. RAG Embedding Model: EmbeddingGemma 300M (Q8_0) — Lightweight semantic search for Open WebUI
download "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf" "embeddinggemma-300M-Q8_0.gguf"

echo ""
echo "=== Summary (${MODELS_DIR}) ==="
ls -lh "${MODELS_DIR}"/*.gguf
du -sh "${MODELS_DIR}"
