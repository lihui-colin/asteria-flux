#!/usr/bin/env bash
# Run from the repository root. Device selection is inherited from CUDA_VISIBLE_DEVICES.
set -euo pipefail
show_usage() {
    echo 'Usage: bash tools/loyal/evaluate.sh TAG MODEL.gguf TASK [TASK ...]'
    echo 'Tasks: tokens valid valid-full test test-full dense-dev dense-test focus-dev focus-test samples ifeval thinking bfcl agent agent-sampling when arc ceval gsm8k aime retrieval smoke bench batched'
    echo 'Set BASE and RUN to the HF checkpoint and the experiment directory.'
    echo 'Set SPLITS to the space-separated training directories to check for ARC and C-Eval overlaps.'
    echo 'Set WHEN_AUDIT_ROOT to use the four archived When2Call exclusions for paired evaluation.'
}
if [[ ${1:-} == --help ]]; then show_usage; exit 0; fi
if (( $# < 3 )); then show_usage >&2; exit 2; fi
tag="$1"
model="$2"
shift 2
if [[ ! "$tag" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then echo "Invalid tag $tag" >&2; exit 2; fi
for task in "$@"; do
    case "$task" in
        tokens|valid|valid-full|test|test-full|dense-dev|dense-test|focus-dev|focus-test|samples|ifeval|thinking|bfcl|agent|agent-sampling|when|arc|ceval|gsm8k|aime|retrieval|smoke|bench|batched) ;;
        *) echo "Unknown task $task" >&2; exit 2 ;;
    esac
done
if [[ ! -r "$model" ]]; then echo "Cannot read $model" >&2; exit 1; fi
run="${RUN:-output/loyal6}"
base="${BASE:-data/models/Qwen/Qwen3.8-27B}"
if [[ -z ${BASE:-} && ! -d "$base" && -r "$run/top172.json" ]]; then
    base=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input"]["checkpoint_path"])' "$run/top172.json")
fi
bin="$run/runtime/bin"
export PYTHONPATH="$run/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$run/nltk_data"
export TRITON_DEFAULT_FP_FUSION=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
shared=(--model "$model" --hf "$base" --server "$bin/llama-server")
default_splits="data extended"
if [[ -r $run/continuation/train.npy ]]; then default_splits+=" continuation"; fi
if [[ -r $run/focus/overlap-full.json ]]; then default_splits+=" focus"; fi
read -r -a splits <<< "${SPLITS:-$default_splits}"
for task in "$@"; do
    case "$task" in
        tokens)
            python -m tools.loyal.check_tokens --hf "$base" --data "$run/data" --model "$model" \
                --tokenize "$bin/llama-tokenize" --output "$run/$tag-tokens.json"
            ;;
        smoke)
            python -u -m tools.loyal.smoke --model "$model" --output "$run/$tag-smoke.json"
            ;;
        bench)
            target="$run/$tag-bench"
            sha256sum "$model" > "$target.sha256.tmp"
            "$bin/llama-bench" -m "$model" -p 512 -n 128 -r 5 -t 8 -ngl 99 -fa on \
                -b 2048 -ub 512 -o json > "$target.json.tmp" 2> "$target.log"
            mv "$target.json.tmp" "$target.json"
            mv "$target.sha256.tmp" "$target.sha256"
            ;;
        batched)
            target="$run/$tag-batched"
            sha256sum "$model" > "$target.sha256.tmp"
            "$bin/llama-batched-bench" -m "$model" -t 8 -ngl 99 -fa on -c 32768 -b 4096 -ub 1024 \
                -npp 128 -ntg 96 -npl 1,2,4,8,12,16,24,32 --output-format jsonl > "$target.log" 2>&1
            grep '^{"n_kv_max":' "$target.log" > "$target.jsonl.tmp"
            test "$(wc -l < "$target.jsonl.tmp")" -eq 8
            mv "$target.jsonl.tmp" "$target.jsonl"
            mv "$target.sha256.tmp" "$target.sha256"
            ;;
        valid|valid-full|test|test-full)
            split="${task%-full}"
            context=2048
            count=()
            if [[ $task == valid ]]; then context=1024; count=(--chunks 8); fi
            if [[ $task == test ]]; then count=(--chunks 32); fi
            target="$run/$tag-$task-ppl.log"
            hash=$(sha256sum "$model")
            printf 'model_sha256=%s\n' "${hash%% *}" > "$target.tmp"
            "$bin/llama-perplexity" -m "$model" -f "$run/data/wiki_$split.txt" \
                -c "$context" -b "$context" -ub 1024 -ngl 99 -fa on -t 8 "${count[@]}" >> "$target.tmp" 2>&1
            grep 'Final estimate' "$target.tmp"
            mv "$target.tmp" "$target"
            ;;
        focus-dev|focus-test)
            python -u -m tools.loyal.metrics --hf "$base" --gguf "$model" --teacher "$run/teacher-focus" \
                --data "$run/focus" --dequant-library "$run/ggml_dequant.so" --split "${task#focus-}" \
                --batch 1 --focused --output "$run/$tag-$task.json"
            ;;
        dense-dev|dense-test)
            split="${task#dense-}"
            options=()
            if [[ $split == test && -r $run/text-overlap.json ]]; then
                options=(--overlap "$run/text-overlap.json" --training)
                for part in "${splits[@]}"; do options+=("$run/$part/train.npy"); done
            fi
            python -u -m tools.loyal.metrics --hf "$base" --gguf "$model" --teacher "$run/teacher" \
                --data "$run/data" --dequant-library "$run/ggml_dequant.so" --split "$split" \
                --output "$run/$tag-$split.json" "${options[@]}"
            ;;
        samples|ifeval|thinking)
            label="$tag"
            options=()
            if [[ $task == samples ]]; then label="$tag-samples"; options=(--limit 0); fi
            if [[ $task == thinking ]]; then
                label="$tag-think-full"
                options=(--thinking --context 8192 --max-new-tokens 4096 --parallel 32)
            fi
            python -u -m tools.loyal.instructions "${shared[@]}" --questions "$run/data/ifeval.jsonl" \
                --output "$run/ifeval/$label.jsonl" "${options[@]}"
            ;;
        bfcl)
            python -u -m tools.loyal.tool_calls "${shared[@]}" --data "$run/data/bfcl" \
                --output "$run/bfcl/$tag.jsonl"
            ;;
        agent|agent-sampling)
            options=()
            if [[ $task == agent-sampling ]]; then options=(--recommended); fi
            python -u -m tools.loyal.agent "${shared[@]}" --data "$run/agent-inputs" \
                --output "$run/$task/$tag.jsonl" "${options[@]}"
            ;;
        arc|ceval|when)
            overlaps=()
            audit=overlap-full.json
            data="$run/data"
            options=()
            if [[ $task == ceval ]]; then audit=overlap-ceval.json; fi
            if [[ $task == when ]]; then
                audit=overlap-when.json
                data="$run/agent-inputs"
                options=(--context 6144)
            fi
            if [[ $task == when && -n ${WHEN_AUDIT_ROOT:-} ]]; then
                for split in data extended continuation focus; do
                    overlaps+=("$WHEN_AUDIT_ROOT/$split/$audit")
                done
            else
                for split in "${splits[@]}"; do overlaps+=("$run/$split/$audit"); done
            fi
            python -u -m tools.loyal.arc "${shared[@]}" --data "$data" --dataset "$task" "${options[@]}" \
                --output "$run/$task/$tag.jsonl" --overlap "${overlaps[@]}"
            ;;
        gsm8k)
            python -u -m tools.loyal.arithmetic "${shared[@]}" --data "$run/data" \
                --output "$run/gsm8k/$tag.jsonl" --parallel 32
            ;;
        aime)
            python -u -m tools.loyal.arithmetic "${shared[@]}" --data "$run/agent-inputs" \
                --output "$run/aime/$tag.jsonl" --contest --context 20480 --max-new-tokens 16384
            ;;
        retrieval)
            python -u -m tools.loyal.retrieval "${shared[@]}" --background "$run/data/wiki_test.txt" \
                --output "$run/retrieval/$tag.jsonl"
            ;;
    esac
done
