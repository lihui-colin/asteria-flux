#!/usr/bin/env bash
# Short response-only QAD pilot from the exact typed-s8 FP32 scales.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 TRITON_DEFAULT_FP_FUSION=1
export BASE=${BASE:-/data01/home/lihui/llm_models/Qwen/Qwen3.8-27B}
root=${ROOT:-$PWD/output/independent/expanded}
export RUN="$root/cache" PYTHONPATH="$root/cache/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WHEN_AUDIT_ROOT="$PWD/output/loyal6"
parent=h1024-balanced-expanded-q128-tools128-typed-literals-responses
init="$root/$parent/step-00008.safetensors"
source_model="$root/h1024-balanced-expanded.gguf"
focus="$root/specialization"
out=${OUT:-$PWD/output/typed8-writing8}
tag=h1024-q128-typed8-writing8
model="$out/$tag.gguf"
mkdir "$out"
exec > >(tee "$out/pilot.log") 2>&1
printf '%s  %s\n' 62ffb6f5a744070deb57819714bf087ba505242511771ec2f69ae80f06fc9a0a "$init" \
    11399d3e17a3d44beeebf1ef30c71b2bbcd5be0454095bd50af5d4cb5a509f17 "$source_model" | sha256sum -c -
python -u -m tools.loyal.distill --hf "$BASE" --gguf "$source_model" --init "$init" \
    --data "$focus/focus" --teacher "$focus/teacher-focus" --focused --typed-curriculum \
    --writing-batches --response-loss --dequant-library "$RUN/ggml_dequant.so" \
    --output "$out/train" --steps 64 --stop-after 8 --batch 1 --accum 2 --lr .00055 \
    --warmup 16 --floor .10 --save-every 8 --eval-every 8 \
    --exclude-overlaps "$focus/focus"/overlap-{full,agent,when}.json
args=(--source "$source_model" --scales "$out/train/step-00008.safetensors" --output "$model" --scale-device cpu)
python -m tools.loyal.freeze "${args[@]}"
python -m tools.loyal.freeze "${args[@]}" --verify-only
test "$(stat -c %s "$model")" = 6163839552
sha256sum "$model" > "$out/model.sha256"
export OMP_NUM_THREADS=8
bash tools/loyal/evaluate.sh "$tag" "$model" ifeval bfcl test-full gsm8k when agent
