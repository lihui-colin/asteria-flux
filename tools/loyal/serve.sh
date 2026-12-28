#!/usr/bin/env bash
# From the repository root. Use only the matching explicit-post build.
set -euo pipefail
run="${RUN:-output/loyal6}"
model="${MODEL:-$run/student.gguf}"
server="$run/runtime/bin/llama-server"
if [[ ! -x "$server" ]]; then
    echo "Missing $server. Build the patched runtime with tools/loyal/build_runtime.sh first." >&2
    exit 1
fi
if [[ ! -r "$model" ]]; then
    echo "Cannot read $model. Set MODEL to the exported GGUF path." >&2
    exit 1
fi
exec "$server" --model "$model" --alias asteria-6gb --host 127.0.0.1 --port "${PORT:-8080}" \
    --ctx-size "${CONTEXT:-8192}" --parallel 1 --gpu-layers "${GPU_LAYERS:-99}" --flash-attn on \
    --jinja --reasoning-format deepseek --temp 1 --top-p 0.95 --top-k 20 --min-p 0 \
    --presence-penalty 1.5 --threads "${OMP_NUM_THREADS:-8}" "$@"
