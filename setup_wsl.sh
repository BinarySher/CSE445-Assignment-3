#!/usr/bin/env bash
# One-time setup inside Ubuntu 22.04 / 24.04 on WSL2. Safe to run again.
# Windows side first (PowerShell):  wsl --install -d Ubuntu-22.04
set -euo pipefail
cd "$(dirname "$0")"
VENV="$HOME/cse445_agent/venv"

sudo apt-get update && sudo apt-get install -y python3-venv python3-pip curl zstd
[ -d "$VENV" ] || { mkdir -p "$HOME/cse445_agent"; python3 -m venv "$VENV"; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
# CPU build of PyTorch: the networks here are small, and the GPU stays free for the LLM.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null; then
  # Flash attention + 8-bit KV cache fit more of the model into a 4 GB GPU.
  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 nohup ollama serve >"$HOME/cse445_agent/ollama.log" 2>&1 &
  sleep 5
fi
ollama pull llama3.2:3b
echo "Ready. Next: source $VENV/bin/activate && python react_agent.py"
