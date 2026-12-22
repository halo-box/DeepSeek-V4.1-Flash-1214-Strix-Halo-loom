#!/usr/bin/env bash
# One-time (and after-update) preparation: toolchain, weights, derived files, Loom package. Idempotent: each step skips
# work whose output is already there and current. FORCE_BUILD=1 rebuilds the package; VERIFY=0 skips the checksum pass;
# ONLY=toolchain stops after the environments (container images).
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$RECIPE"
say() { printf '\033[1m[prepare]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[prepare] %s\033[0m\n' "$*" >&2; exit 1; }

venv() {   # directory, packages: with uv when it is there, else python3 -m venv
  local dir=$1; shift
  if command -v uv > /dev/null; then
    uv venv --quiet --allow-existing --python "$PYTHON_VERSION" "$dir" && uv pip install --quiet --python "$dir/bin/python" "$@"
  else
    python3 -m venv "$dir" || die "python3 -m venv failed: install uv (https://docs.astral.sh/uv/) or your distribution's python3-venv package"
    "$dir/bin/pip" install --quiet "$@"
  fi
}

# ---------------------------------------------------------------- toolchain
if [[ ! -x "$LOOM_BIN/loom-serve" ]]; then
  say "installing hrx-loom $LOOM_VERSION into $LOOM_VENV"
  venv "$LOOM_VENV" "hrx-loom==$LOOM_VERSION"
fi
if [[ ! -x "$PY" ]] || ! "$PY" -c "import numpy, safetensors, tokenizers, jinja2, gguf, huggingface_hub" 2>/dev/null; then
  say "creating the prepare venv $PY_VENV"
  venv "$PY_VENV" numpy==2.5.5 safetensors==0.8.0 tokenizers==0.23.3 jinja2==3.1.6 gguf==0.19.0 huggingface_hub==2.8.0
fi
if [[ ! -d "$LOOM_SKILLS_DIR/.git" ]]; then
  say "cloning loom-skills"
  git clone --quiet "$LOOM_SKILLS_REPO" "$LOOM_SKILLS_DIR"
fi
if [[ "$(git -C "$LOOM_SKILLS_DIR" rev-parse --short=9 HEAD)" != "${LOOM_SKILLS_REF:0:9}" ]]; then
  git -C "$LOOM_SKILLS_DIR" fetch --quiet origin
  git -C "$LOOM_SKILLS_DIR" checkout --quiet "$LOOM_SKILLS_REF"
fi
[[ "${ONLY:-}" == toolchain ]] && exit 0

# ---------------------------------------------------------------- weights
hf_get() {   # repo dir [include patterns...]
  local repo=$1 dir=$2; shift 2
  [[ "$AUTO_DOWNLOAD" == 1 ]] || die "$dir is incomplete and AUTO_DOWNLOAD=0"
  say "downloading $repo -> $dir"
  local inc=(); for p in "$@"; do inc+=(--include "$p"); done
  "$PY_VENV/bin/hf" download "$repo" --local-dir "$dir" "${inc[@]}"
}
[[ -f "$MODEL_DIR/SHA256SUMS" && -f "$MODEL_DIR/model.safetensors.index.json" ]] || hf_get "$MODEL_REPO" "$MODEL_DIR"
for s in 47 48; do
  [[ -f "$ENGRAM_DIR/model-000$s-of-00048.safetensors" ]] || hf_get "$ENGRAM_REPO" "$ENGRAM_DIR" "model-000$s-of-00048.safetensors"
done
if [[ "${VERIFY:-1}" == 1 && ! -f "$MODEL_DIR/.loom-verified" ]]; then
  say "verifying the quant (SHA256SUMS without the .md files, a few minutes)"   # its README.md changed after SHA256SUMS was written
  (cd "$MODEL_DIR" && grep -v '\.md$' SHA256SUMS | sha256sum -c --quiet) || die "quant checksum mismatch in $MODEL_DIR"
  touch "$MODEL_DIR/.loom-verified"
fi
if [[ "${VERIFY:-1}" == 1 && ! -f "$ENGRAM_DIR/.loom-verified" ]]; then
  say "verifying the Engram shards (external_engram.sha256)"
  (cd "$ENGRAM_DIR" && sha256sum -c --quiet "$MODEL_DIR/external_engram.sha256") || die "Engram checksum mismatch in $ENGRAM_DIR"
  touch "$ENGRAM_DIR/.loom-verified"
fi

# ---------------------------------------------------------------- derived files
mkdir -p ref/ds-inference "$WORK_DIR"
for f in tokenizer.json tokenizer_config.json config.json chat_template.jinja; do
  [[ -f "$MODEL_DIR/$f" ]] && cp -u "$MODEL_DIR/$f" ref/
done
cp -u ds4/model/inference_config.json ref/ds-inference/config.json
export DS4_MODEL_DIR="$MODEL_DIR" DS4_WORK_DIR="$WORK_DIR"
derive() {   # file, what it is, script, arguments before the output
  local out="$WORK_DIR/$1.safetensors" what=$2 script=$3; shift 3
  [[ -f "$out" ]] && return
  say "writing ${out##*/} ($what)"
  "$PY" "$script" "$@" "$out.part.safetensors"
  mv "$out.part.safetensors" "$out"
}
derive ds4-aux "RoPE tables, Engram token map" ds4/make_aux.py
derive ds4-aux-parts "copies for the split programs" ds4/make_aux_parts.py "$WORK_DIR/ds4-aux.safetensors"
derive ds4-woa "grouped attention output, 0.8 GiB" ds4/make_woa.py
derive ds4-mtp "drafter experts, 2.5 GiB" ds4/make_mtp.py
if [[ ! -f "$WORK_DIR/ds4-moe.safetensors" ]]; then
  say "packing the routed experts (99.5 GiB, the same EXL3 bytes regrouped per layer; some minutes)"
  "$PY" ds4/make_pack.py "$WORK_DIR/ds4-moe.safetensors.part"
  mv "$WORK_DIR/ds4-moe.safetensors.part" "$WORK_DIR/ds4-moe.safetensors"
fi
ln -sfnr "$ENGRAM_DIR/model-00047-of-00048.safetensors" "$WORK_DIR/ds4-engram-1.safetensors"   # relative: valid in a container that mounts the folders elsewhere
ln -sfnr "$ENGRAM_DIR/model-00048-of-00048.safetensors" "$WORK_DIR/ds4-engram-14.safetensors"

# ---------------------------------------------------------------- Loom package
stamp="$(cat kit/*.py kit/draft/*.py kit/vision/*.py x3k/gen_*.py ds4/make_cfg.py ds4/chat/*.json ds4/chat/*.loom | sha256sum | cut -c1-16) $CONTEXT $PREFILL $DRAFT_DEPTH $ROWS $MAX_TOKENS $PREFIX_CACHE $SERVED_NAME $LOOM_VERSION $LOOM_SKILLS_REF $VISION"
if [[ "${FORCE_BUILD:-0}" == 1 || ! -f "$BUILD_DIR/pkg/model.json" || "$(cat "$BUILD_DIR/.stamp" 2>/dev/null)" != "$stamp" ]]; then
  say "building the Loom package (context $CONTEXT, prefill $PREFILL; a few minutes)"
  mkdir -p "$BUILD_DIR" "$LOG_DIR"
  DS4_VISION="$VISION" DS4_DSPARK=1 "$PY" ds4/make_cfg.py "$BUILD_DIR/cfg.json" --context "$CONTEXT"
  rm -rf "$BUILD_DIR/pkg"
  # reading the next chunk's Engram rows ahead (DS4_ENGRAM_AHEAD=1) is 1 to 4% faster on cold long prompts, but shared prompt starts end 4,096 tokens earlier
  DS4_ENGRAM_AHEAD=0 LOOM_RDNA4=0 LOOM_KB_ROOT="$LOOM_SKILLS_DIR/skills/loom-kb" PATH="$LOOM_BIN:$PATH" "$PY" kit/build.py "$BUILD_DIR/cfg.json" "$BUILD_DIR/pkg" \
    --tokenizer ref/tokenizer.json --context "$CONTEXT" --pool "$CONTEXT" --memory-gib 400 --prefill "$PREFILL" --rows "$ROWS" --max-tokens "$MAX_TOKENS" \
    --draft dflash --draft-depth "$DRAFT_DEPTH" --model-id "$SERVED_NAME" > "$LOG_DIR/build.log" 2>&1 || { tail -30 "$LOG_DIR/build.log"; die "build failed (log: $LOG_DIR/build.log)"; }
  "$PY" - "$BUILD_DIR/pkg/model.json" "$PREFIX_CACHE" << 'EOS'
import json, sys
path, places = sys.argv[1], int(sys.argv[2])
card = json.load(open(path))
for preset in card["presets"].values():
    preset["execution"]["prefix_cache_capacity"] = places
json.dump(card, open(path, "w"), indent=2)
EOS
  echo "$stamp" > "$BUILD_DIR/.stamp"
fi
say "ready: $BUILD_DIR/pkg"
