#!/usr/bin/env bash
# Reuse the H1024 expanded exports, their cached answers and the archived Loyal baseline.
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() {
    cat <<'EOF'
Usage: bash tools/loyal/expanded_candidates.sh plan [PROFILE ...]
       bash tools/loyal/expanded_candidates.sh eval|pair|probe|bfcl PROFILE [PROFILE ...]
       bash tools/loyal/expanded_candidates.sh mix PROFILE Q256_ATTENTION_PERCENT Q256_MLP_PERCENT
Profiles: general128, typed8 (general128 plus 8 typed steps), q512, q768, q256 or a mix tag.
Use bfcl for a single task, eval for the remaining tasks and pair for offline scoring.
Example: mix typed8 50 25 produces mix-typed8-q256-a50-m25.
Set CUDA_VISIBLE_DEVICES to the desired GPU for eval/probe. The mix runs on CPU.
EOF
}
action=${1:---help}
if [[ $action == --help ]]; then usage; exit 0; fi
shift
if [[ $action == plan && $# == 0 ]]; then set -- typed8 general128 q512 q768; fi
if (( $# == 0 )); then usage >&2; exit 2; fi

work="$PWD/output/independent/expanded"
out="$PWD/output/expanded-check"
prefix=h1024-balanced-expanded
export RUN="$work/cache" WHEN_AUDIT_ROOT="$PWD/experiments/loyal_6gb/results"
export BASE="${BASE:-/data01/home/lihui/llm_models/Qwen/Qwen3.8-27B}"
export PYTHONPATH="$RUN/deps:$PWD" NLTK_DATA="$RUN/nltk_data" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# The cached pyarrow wheel is built for CPython 3.12.
if [[ -x /opt/extdata/.conda/envs/py312/bin/python ]]; then
    export PATH="/opt/extdata/.conda/envs/py312/bin:$PATH"
fi

select_candidate() {
    case "$1" in
        general128) tag=$prefix-general128-q128 ;;
        typed8) tag=$prefix-general128-q128-tools128-typed-literals-responses-s8 ;;
        q256|q512|q768) tag=$prefix-$1 ;;
        mix-*) [[ $1 =~ ^mix-(typed8|general128|q512|q768)-q256-a[0-9]+-m[0-9]+$ ]] || return 2
               tag=$1; model="$out/mixes/$tag.gguf"; return ;;
        *) echo "Unknown candidate $1" >&2; exit 2 ;;
    esac
    model="$work/$tag.gguf"
}

if [[ $action == mix ]]; then
    percent='^(0|[1-9][0-9]?|100)$'
    if [[ $# != 3 || ! $1 =~ ^(typed8|general128|q512|q768)$ || ! $2 =~ $percent || ! $3 =~ $percent ]]; then
        usage >&2; exit 2
    fi
    export CUDA_VISIBLE_DEVICES=
    select_candidate "$1"
    base=${model%.gguf}.json
    select_candidate "mix-$1-q256-a$2-m$3"
    stem=${model%.gguf}
    mkdir -p "$out/mixes"
    args=(--source "$work/$prefix.gguf" --base "$base" --donor "$work/$prefix-q256.json"
          --attention "$(awk -v n="$2" 'BEGIN {print n/100}')" --mlp "$(awk -v n="$3" 'BEGIN {print n/100}')"
          --output "$stem.safetensors")
    if [[ -e $stem.safetensors ]]; then args+=(--verify-only); fi
    python -m tools.loyal.mix_snapshots "${args[@]}" | tee "$stem.mix.json.tmp"
    mv "$stem.mix.json.tmp" "$stem.mix.json"
    args=(--source "$work/$prefix.gguf" --scales "$stem.safetensors" --output "$model" --scale-device cpu)
    if [[ ! -e $model ]]; then python -m tools.loyal.freeze "${args[@]}"; fi
    python -m tools.loyal.freeze "${args[@]}" --verify-only
    echo "$model"
    exit
fi

for profile in "$@"; do
    select_candidate "$profile"
    if [[ ! -r $model || ! -s $model ]]; then echo "Missing $model" >&2; exit 1; fi
    tasks=()
    for task in bfcl ifeval gsm8k agent when; do
        stem="$RUN/$task/$tag"
        if [[ ! -s $stem.scores.json || ! -s $stem.jsonl || ! -s $stem.settings.json ||
              ( $task =~ ^(bfcl|ifeval|gsm8k)$ && ! -s $stem.flags.json ) ]]; then
            tasks+=("$task")
        fi
    done
    case "$action" in
        plan) echo "$profile ($tag) pending: ${tasks[*]:-none}"; continue ;;
        bfcl)
            if [[ " ${tasks[*]} " == *" bfcl "* ]]; then
                bash tools/loyal/evaluate.sh "$tag" "$model" bfcl
            fi
            python -m tools.loyal.controls --results "$out/controls/$tag" collect --root "$RUN" \
                --candidate "$tag" --model "$model" --task bfcl
            continue ;;
        probe)
            mkdir -p "$out/dev"
            for probe in boolean_probe decision_probe; do
                report="$out/dev/$tag-$probe.json"
                args=(--model "$model" --hf "$BASE" --output "$report")
                if [[ ! -s $report ]]; then
                    python -m "tools.loyal.$probe" "${args[@]}" --server "$RUN/runtime/bin/llama-server"
                fi
                python -m "tools.loyal.$probe" "${args[@]}" --verify
            done
            continue ;;
        eval)
            if (( ${#tasks[@]} )); then
                bash tools/loyal/evaluate.sh "$tag" "$model" "${tasks[@]}"
            fi ;;
        pair)
            if (( ${#tasks[@]} )); then
                echo "$profile still needs ${tasks[*]}" >&2
                exit 1
            fi ;;
        *) usage >&2; exit 2 ;;
    esac
    dest="$out/paired/$tag"
    python -m tools.loyal.paired_eval --root "$RUN" --candidate "$tag" --model "$model" --output "$dest"
    python -m tools.loyal.paired_eval --verify-results "$dest"
    echo "$dest/summary.json"
done
