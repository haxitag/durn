#!/bin/bash
# 一键复现：Durn 基线 / Durn+紧凑启发式 / 外部神经基线，同一冻结划分。
# 可选：
#   ./scripts/heuristic-head2head.sh --ollama-model qwen3.5:9b
#   ./scripts/heuristic-head2head.sh --ollama-model qwen3.5 --ollama-host http://localhost:11434
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DICT="${DURN_EVAL_DICT:-$ROOT_DIR/mobile/android/app/src/main/assets/durn-base.ddb}"
OUT_DIR="${DURN_HEAD2HEAD_OUT:-$ROOT_DIR/dist/heuristic-head2head}"
MODEL_DIR="${DURN_HEAD2HEAD_MODELS:-$ROOT_DIR/dist/hf-models}"
CXX="${CXX:-g++}"
OLLAMA_MODEL=""
OLLAMA_HOST="http://localhost:11434"
SPLIT="${DURN_HEAD2HEAD_SPLIT:-test}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ollama-model) OLLAMA_MODEL="${2:-}"; shift 2 ;;
    --ollama-host) OLLAMA_HOST="${2:-}"; shift 2 ;;
    --split) SPLIT="${2:-}"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR" "$MODEL_DIR"
python3 "$ROOT_DIR/tools/durn-eval/build_head2head_data.py"

# Current branch engine = Durn + prefix heuristic.
"$CXX" -std=c++17 -O2 -I "$ROOT_DIR/Sources/DurnEngineC/include" \
  "$ROOT_DIR/tools/durn-eval/head2head_durn.cpp" \
  "$ROOT_DIR/Sources/DurnEngineC/durn_engine.cpp" \
  "$ROOT_DIR/Sources/DurnEngineC/rime_algebra.cpp" \
  -o "$OUT_DIR/head2head_durn"

# main engine = Durn baseline before the prefix heuristic.
MAIN_DIR="$OUT_DIR/main-engine"
mkdir -p "$MAIN_DIR/include"
git -C "$ROOT_DIR" show main:Sources/DurnEngineC/durn_engine.cpp > "$MAIN_DIR/durn_engine.cpp"
git -C "$ROOT_DIR" show main:Sources/DurnEngineC/rime_algebra.cpp > "$MAIN_DIR/rime_algebra.cpp"
git -C "$ROOT_DIR" show main:Sources/DurnEngineC/include/DurnEngineC.h > "$MAIN_DIR/include/DurnEngineC.h"
git -C "$ROOT_DIR" show main:Sources/DurnEngineC/include/RimeAlgebra.h > "$MAIN_DIR/include/RimeAlgebra.h"
"$CXX" -std=c++17 -O2 -I "$MAIN_DIR/include" -I "$ROOT_DIR/Sources/DurnEngineC/include" \
  "$ROOT_DIR/tools/durn-eval/head2head_durn.cpp" \
  "$MAIN_DIR/durn_engine.cpp" \
  "$MAIN_DIR/rime_algebra.cpp" \
  -o "$OUT_DIR/head2head_durn_main"

PREFIX="$ROOT_DIR/tests/data/ime-head2head/prefix.jsonl"
TEMPORAL="$ROOT_DIR/tests/data/ime-head2head/temporal.jsonl"

echo "[head2head] Durn baseline"
"$OUT_DIR/head2head_durn_main" --dict "$DICT" --data "$PREFIX" --out "$OUT_DIR/prefix-durn-baseline.jsonl" --mode baseline
"$OUT_DIR/head2head_durn_main" --dict "$DICT" --data "$TEMPORAL" --out "$OUT_DIR/temporal-durn-baseline.jsonl" --mode baseline

echo "[head2head] Durn + compact heuristic"
"$OUT_DIR/head2head_durn" --dict "$DICT" --data "$PREFIX" --out "$OUT_DIR/prefix-durn-hl.jsonl" --mode baseline
"$OUT_DIR/head2head_durn" --dict "$DICT" --data "$TEMPORAL" --out "$OUT_DIR/temporal-durn-hl.jsonl" --mode heuristic --min-bigram 2

need_model() {
  local repo="$1" dest="$2"
  if [[ ! -f "$dest/config.json" ]]; then
    echo "[head2head] download $repo"
    python3 - "$repo" "$dest" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
  fi
}

need_model "uer/gpt2-chinese-cluecorpussmall" "$MODEL_DIR/uer__gpt2-chinese-cluecorpussmall"
need_model "Qwen/Qwen2.5-0.5B-Instruct" "$MODEL_DIR/Qwen__Qwen2.5-0.5B-Instruct"

run_neural() {
  local backend="$1" model_dir="$2" task="$3" cand="$4" src="$5"
  python3 "$ROOT_DIR/tools/durn-eval/head2head_neural.py" \
    --backend "$backend" --model-dir "$model_dir" \
    --candidates "$cand" --source "$src" --split "$SPLIT" \
    --out "$OUT_DIR/${task}-${backend}.json"
}

echo "[head2head] GPT2 Chinese reranker"
run_neural gpt2-zh "$MODEL_DIR/uer__gpt2-chinese-cluecorpussmall" prefix \
  "$OUT_DIR/prefix-durn-hl.jsonl" "$PREFIX"
run_neural gpt2-zh "$MODEL_DIR/uer__gpt2-chinese-cluecorpussmall" temporal \
  "$OUT_DIR/temporal-durn-hl.jsonl" "$TEMPORAL"

echo "[head2head] Qwen2.5-0.5B-Instruct picker"
run_neural qwen25-05b "$MODEL_DIR/Qwen__Qwen2.5-0.5B-Instruct" prefix \
  "$OUT_DIR/prefix-durn-hl.jsonl" "$PREFIX"
run_neural qwen25-05b "$MODEL_DIR/Qwen__Qwen2.5-0.5B-Instruct" temporal \
  "$OUT_DIR/temporal-durn-hl.jsonl" "$TEMPORAL"

if [[ -n "$OLLAMA_MODEL" ]]; then
  echo "[head2head] Ollama model $OLLAMA_MODEL @ $OLLAMA_HOST think=false"
  python3 "$ROOT_DIR/tools/durn-eval/head2head_neural.py" \
    --backend ollama --ollama-model "$OLLAMA_MODEL" --ollama-host "$OLLAMA_HOST" \
    --candidates "$OUT_DIR/prefix-durn-hl.jsonl" --source "$PREFIX" --split "$SPLIT" \
    --out "$OUT_DIR/prefix-ollama.json"
  python3 "$ROOT_DIR/tools/durn-eval/head2head_neural.py" \
    --backend ollama --ollama-model "$OLLAMA_MODEL" --ollama-host "$OLLAMA_HOST" \
    --candidates "$OUT_DIR/temporal-durn-hl.jsonl" --source "$TEMPORAL" --split "$SPLIT" \
    --out "$OUT_DIR/temporal-ollama.json"
fi

python3 "$ROOT_DIR/tools/durn-eval/summarize_head2head.py" \
  --out-dir "$OUT_DIR" --split "$SPLIT" \
  --ollama-model "$OLLAMA_MODEL"

echo "[head2head] core heuristic sizes"
wc -c -l "$ROOT_DIR/Sources/DurnEngineC/include/PrefixCompletionRank.h" \
  "$ROOT_DIR/Sources/DurnEngineC/include/CausalPersonalize.h"
echo "[head2head] wrote $OUT_DIR"
