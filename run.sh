#!/usr/bin/env bash
# تشغيل Tally بسرعة: يشغّل Ollama إن لم يكن شغّالاً (للملخصات) ثم الخادم ويفتح المتصفح.
#   ./run.sh              # الإعدادات من config.toml
#   ./run.sh 9000         # منفذ آخر
#   ./run.sh --no-open    # بدون فتح المتصفح
# أي خيارات أخرى تُمرَّر إلى server.py (مثل --log-level DEBUG).
# ترجمة الفيديوهات للملخصات (مرة واحدة): pip install --target .vendor youtube-transcript-api
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

open_flag="--open"
args=()
for a in "$@"; do
  if [[ "$a" == "--no-open" ]]; then open_flag=""; else args+=("$a"); fi
done

ollama_pid=""
cleanup() { [[ -n "$ollama_pid" ]] && kill "$ollama_pid" 2>/dev/null || true; }
trap cleanup EXIT

if command -v ollama >/dev/null 2>&1; then
  if ! curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Starting Ollama..."
    ollama serve >/dev/null 2>&1 &
    ollama_pid=$!
  fi
else
  echo "Note: ollama not found; summaries will be unavailable." >&2
fi

python3 server.py $open_flag ${args[@]+"${args[@]}"}
