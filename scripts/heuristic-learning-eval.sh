#!/bin/bash
# 一键复现：Linux 上编译 C++17 内核并跑 Heuristic Learning 评测。
# 不依赖 Swift / IMKit / macOS。词典使用仓库内 Android 随包 DDB。
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DICT="${DURN_EVAL_DICT:-$ROOT_DIR/mobile/android/app/src/main/assets/durn-base.ddb}"
GATE="$ROOT_DIR/tests/data/ranking-quality.tsv"
OUT_DIR="${DURN_EVAL_OUT:-$ROOT_DIR/dist/heuristic-eval}"
CXX="${CXX:-g++}"

mkdir -p "$OUT_DIR"
"$CXX" -std=c++17 -O2 -I "$ROOT_DIR/Sources/DurnEngineC/include" \
  "$ROOT_DIR/tools/durn-eval/heuristic_eval.cpp" \
  "$ROOT_DIR/Sources/DurnEngineC/durn_engine.cpp" \
  "$ROOT_DIR/Sources/DurnEngineC/rime_algebra.cpp" \
  -o "$OUT_DIR/heuristic_eval"

echo "[heuristic-eval] dict=$DICT"
"$OUT_DIR/heuristic_eval" "$DICT" "$GATE" "$OUT_DIR/report.json" | tee "$OUT_DIR/report.txt"

if [[ -f "$ROOT_DIR/Sources/DurnEngineC/include/PrefixCompletionRank.h" ]]; then
  bytes=$(wc -c < "$ROOT_DIR/Sources/DurnEngineC/include/PrefixCompletionRank.h" | tr -d ' ')
  lines=$(wc -l < "$ROOT_DIR/Sources/DurnEngineC/include/PrefixCompletionRank.h" | tr -d ' ')
  echo "[heuristic-eval] core_heuristic_bytes=$bytes lines=$lines"
fi
echo "[heuristic-eval] wrote $OUT_DIR/report.json"
