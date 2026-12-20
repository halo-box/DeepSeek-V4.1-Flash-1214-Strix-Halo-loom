#!/usr/bin/env bash
# Recipe configuration. Every value can be overridden in scripts/local.sh (copy scripts/local.sh.example) or the environment.
RECIPE="${RECIPE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[[ -f "$RECIPE/scripts/local.sh" ]] && source "$RECIPE/scripts/local.sh"

# ---------------------------------------------------------------- weights
MODEL_REPO="${MODEL_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/ds41-1214/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
ENGRAM_REPO="${ENGRAM_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
ENGRAM_DIR="${ENGRAM_DIR:-$HOME/models/ds41-1214/DeepSeek-V4.1-Flash-1214}"
WORK_DIR="${WORK_DIR:-$HOME/models/ds41-1214/loom}"            # derived files (103.4 GiB) and links to the Engram shards
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"

# ---------------------------------------------------------------- toolchain
LOOM_VERSION="${LOOM_VERSION:-0.3.0}"
PYTHON_VERSION="${PYTHON_VERSION:-3.13}"                     # the environments uv creates
LOOM_VENV="${LOOM_VENV:-$RECIPE/.venv-loom}"
LOOM_SKILLS_REPO="${LOOM_SKILLS_REPO:-https://github.com/loom-fun/loom-skills.git}"
LOOM_SKILLS_REF="${LOOM_SKILLS_REF:-f47044f99}"
LOOM_SKILLS_DIR="${LOOM_SKILLS_DIR:-$RECIPE/.cache/loom-skills}"
PY_VENV="${PY_VENV:-$RECIPE/.venv}"                           # numpy / safetensors / tokenizers for prepare and tools

# ---------------------------------------------------------------- package
BUILD_DIR="${BUILD_DIR:-$RECIPE/build}"
CONTEXT="${CONTEXT:-1048576}"                                 # tokens a request may use; all requests share one pool of this size
PREFILL="${PREFILL:-4096}"                                    # prompt tokens a step; 6144 and more do not fit in MEMORY_BYTES
DRAFT_DEPTH="${DRAFT_DEPTH:-7}"                               # 0 turns speculative decoding off
ROWS="${ROWS:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"                          # longest reply, thinking included
PREFIX_CACHE="${PREFIX_CACHE:-48}"                            # shared prompt starts kept for new conversations, 10 to 17 MB each; Loom's own default is 2, and 0.3.0 never replaces them
VISION="${VISION:-}"                                          # image input: empty = on when the quant has vision.safetensors, 0 = off, 1 = required
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214}"

# ---------------------------------------------------------------- serving
HOST="${HOST:-127.0.0.1}"                                     # loom-serve has no API key: keep it on loopback or behind a proxy
PORT="${PORT:-8888}"
MEMORY_BYTES="${MEMORY_BYTES:-123000000000}"                  # needs kho=off (all 121 GiB usable); 124 GB made the kernel kill processes
MIN_FREE_GIB="${MIN_FREE_GIB:-117}"                           # usable memory (MemAvailable - CmaFree) start.sh wants before it loads
WORKERS="${WORKERS:-8}"
LOG_DIR="${LOG_DIR:-$RECIPE/logs}"
RUN_DIR="${RUN_DIR:-$RECIPE/run}"
READY_WAIT="${READY_WAIT:-1200}"

# ---------------------------------------------------------------- memory guard
MEMGUARD="${MEMGUARD:-1}"
MEMGUARD_FLOOR_GIB="${MEMGUARD_FLOOR_GIB:-5}"
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_HARD_GIB="${MEMGUARD_HARD_GIB:-3}"

LOOM_BIN="$LOOM_VENV/bin"
PY="$PY_VENV/bin/python"
