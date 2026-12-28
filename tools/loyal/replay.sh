#!/usr/bin/env bash
# Run at the repository root. Device placement is inherited from CUDA_VISIBLE_DEVICES.
set -euo pipefail
stages=(runtime data focus-data calibrate teacher-a scale-a teacher-b extend teacher-c continue-c publish teacher-d focus-d agent-publish)
independent=(runtime inputs overlaps float teacher-a audit-teacher top fit distill)
tool_stages=(tool-inputs tool-audit tool-teacher audit-tool-teacher tool-distill)
GENERAL_MIX="${GENERAL_MIX:-initial}"
TEACHER_CPU_VOCAB="${TEACHER_CPU_VOCAB:-0}"
TEACHER_SCOPE="${TEACHER_SCOPE:-full}"
teacher_options=()
if [[ $TEACHER_CPU_VOCAB == 1 ]]; then teacher_options+=(--cpu-vocabulary); fi
focus_teacher_options=("${teacher_options[@]}")
if [[ -n ${FOCUS_TEACHER_SOURCE:-} ]]; then
    focus_teacher_options+=(--reuse-focus "$FOCUS_TEACHER_SOURCE")
fi
TOOL_STEPS="${TOOL_STEPS:-0}"
TOOL_SNAPSHOT="${TOOL_SNAPSHOT:-$TOOL_STEPS}"
TOOL_MIX="${TOOL_MIX:-all}"
TOOL_LITERALS="${TOOL_LITERALS:-0}"
TOOL_LOSS="${TOOL_LOSS:-mixed}"
TOOL_TARGET="${TOOL_TARGET:-all}"
if [[ $TOOL_STEPS != 0 ]]; then independent+=("${tool_stages[@]}"); fi
independent+=(freeze verify-model verify-dev)
full=("${independent[@]}" oracle recipe evaluate-model evidence pair-model control-tasks recovery heldout align-model)
independent+=(evaluate-model evidence accept)
show_usage() {
    echo "Usage: bash tools/loyal/replay.sh [--plan] all | STAGE [STAGE ...]"
    echo "Stages: ${stages[*]}"
    echo "Independent from BF16: independent (or individual stages: ${independent[*]})"
    echo "Including CPU rebuild, calibrated controls, recovery and held-out data: independent-full"
    echo "Optional CPU verifications: oracle recipe"
    echo "Optional comparisons after inference: control-tasks recovery heldout"
    echo "Optional independent tool recovery: ${tool_stages[*]}"
    echo "GENERAL_MIX=expanded adds 8192 general sequences and preserves the first 128 calibration rows."
    echo "GENERAL_ONLY_STEPS excludes whole batches from tools or nemo_tool for this expanded-training prefix."
    echo "STRATIFIED_STEPS sets a prefix with 32 ordinary steps, then groups of 6 constraint, 6 tool and 4 other batches."
    echo "TEACHER_CPU_VOCAB=1 keeps the BF16 vocabulary tables in host memory during teacher caching."
    echo "FOCUS_TEACHER_SOURCE optionally reuses exact matches in an audited specialization directory."
    echo "TEACHER_SCOPE=scheduled computes only the general BF16 shards used through SNAPSHOT after exclusions."
    echo "TOOL_STEPS enables a second training schedule. TOOL_SNAPSHOT selects its final checkpoint."
    echo "TOOL_MIX=instructions retains only tool-training batches containing instructions or writing."
    echo "TOOL_MIX=format rebuilds the training mix with case, punctuation, paragraph and arithmetic examples."
    echo "TOOL_MIX=languages replaces 32 constraint rows with verified multilingual replies and Q&A pairs."
    echo "TOOL_MIX=composed adds another 32 rows of simultaneous writing constraints to the multilingual mix."
    echo "TOOL_MIX=typed uses real boolean calls with varied type documentation in the composed mix."
    echo "TOOL_MIX=writing keeps whole typed-corpus batches with writing or format exercises and no calls."
    echo "TOOL_MIX=routing replaces 32 math rows with first-action and clarification choices."
    echo "TOOL_MIX=availability uses 32 math rows for named commands with changing tool availability."
    echo "TOOL_LITERALS=1 weights true, false and null values in tool-training actions."
    echo "TOOL_LOSS=responses uses mixed assistant supervision. TOOL_LOSS=ce uses only assistant cross entropy."
    echo "TOOL_TARGET=mlp or attention limits second-stage scale updates to one family of matrices."
    echo "Set WORK, STEPS, SNAPSHOT to place and choose the independent training run."
    echo "SAVE_INTERVAL overrides the interval between independent recovery snapshots, preserving eval cadence."
    echo "GENERAL_EVAL_INTERVAL sets the validation interval for general distillation (default 64)."
    echo "QAD_MODE=det requires deterministic PyTorch training. QAD_MODE=repeat isolates a standard rerun."
    echo "AVERAGE_FROM averages general checkpoints through SNAPSHOT at AVERAGE_INTERVAL (16, 32, default 64)."
    echo "CALIBRATION_PERCENT retains 1–99 percent of the original calibrated log scales."
    echo "CALIBRATION_SCOPE=mlp or attention restricts this interpolation to one projection family."
    echo "One visible CUDA device uses two gradient accumulation steps during independent training."
    echo "TQ_ACTIVE sets nonzero trits per 256 after fitting (default 172, e.g. 139 for the control)."
    echo "Set EVAL_PARALLEL=1 to split complete tasks across two to four visible GPUs."
    echo "SCALE_DEVICE=cuda matches CUDA distillation. Use cpu for a CPU-only scale export."
    echo "Independent control: uniform-d"
    echo "Set BASE to the BF16 model and RUN to a new directory. Optional BLOCK, REORDER and RUNTIME_PATCH."
    echo "See experiments/loyal_6gb/reproduce.md for requirements, evaluation and controls."
}
plan=0
if [[ ${1:-} == --help ]]; then show_usage; exit 0; fi
if [[ ${1:-} == --plan ]]; then plan=1; shift; fi
if (( $# == 0 )); then show_usage >&2; exit 2; fi
if [[ $1 == all && $# == 1 ]]; then set -- "${stages[@]}"; fi
if [[ $1 == independent && $# == 1 ]]; then set -- "${independent[@]}"; fi
if [[ $1 == independent-full && $# == 1 ]]; then set -- "${full[@]}"; fi
for step in "$@"; do
    if [[ $step == tool-distill && $TOOL_STEPS == 0 ]]; then
        echo "Set TOOL_STEPS to train on tool trajectories" >&2
        exit 2
    fi
    if [[ ! "$step" =~ ^[a-z-]+$ || " ${stages[*]} ${independent[*]} ${tool_stages[*]} ${full[*]} uniform-d " != *" $step "* ]]; then
        echo "Unknown stage $step" >&2
        exit 2
    fi
done
export RUN="${RUN:-output/loyal6-replay}" BASE="${BASE:-data/models/Qwen/Qwen3.8-27B}"
export RUNTIME_PATCH="${RUNTIME_PATCH:-data/models/LoyalAI/loyal-6gb/runtime}"
export BLOCK="${BLOCK:-512}" REORDER="${REORDER:-balanced}"
# The reproducible main route starts from BF16 and creates its own rotation.
# Set ROTATION=identity only for the no-rotation control experiment.
export ROTATION="${ROTATION:-independent}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-12}"
export PYTHONPATH="$RUN/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}" TRITON_DEFAULT_FP_FUSION=1
WORK="${WORK:-$RUN/independent}"
STEPS="${STEPS:-512}"
SNAPSHOT="${SNAPSHOT:-$STEPS}"
AVERAGE_FROM="${AVERAGE_FROM:-0}"
AVERAGE_INTERVAL="${AVERAGE_INTERVAL:-64}"
GENERAL_ONLY_STEPS="${GENERAL_ONLY_STEPS:-0}"
STRATIFIED_STEPS="${STRATIFIED_STEPS:-0}"
GENERAL_EVAL_INTERVAL="${GENERAL_EVAL_INTERVAL:-64}"
CALIBRATION_PERCENT="${CALIBRATION_PERCENT:-0}"
CALIBRATION_SCOPE="${CALIBRATION_SCOPE:-all}"
SCALE_DEVICE="${SCALE_DEVICE:-cuda}"
TQ_ACTIVE="${TQ_ACTIVE:-172}"
if [[ ! $BLOCK =~ ^[1-9][0-9]*$ || ! $REORDER =~ ^(none|rms|balanced)$ ||
      ( -n ${SAVE_INTERVAL:-} && ! $SAVE_INTERVAL =~ ^[1-9][0-9]*$ ) ||
      ! $GENERAL_MIX =~ ^(initial|expanded)$ ||
      ! $GENERAL_EVAL_INTERVAL =~ ^[1-9][0-9]*$ ||
      ! $GENERAL_ONLY_STEPS =~ ^(0|[1-9][0-9]{0,4})$ ||
      ( $GENERAL_ONLY_STEPS != 0 && $GENERAL_MIX != expanded ) ||
      ! $STRATIFIED_STEPS =~ ^(0|[1-9][0-9]{0,4})$ ||
      ( $STRATIFIED_STEPS != 0 && ( $GENERAL_MIX != expanded || $GENERAL_ONLY_STEPS != 0 ) ) ||
      ! $CALIBRATION_PERCENT =~ ^(0|[1-9][0-9]?)$ ||
      ! $CALIBRATION_SCOPE =~ ^(all|mlp|attention)$ ||
      ( $CALIBRATION_PERCENT == 0 && $CALIBRATION_SCOPE != all ) ||
      ( $CALIBRATION_PERCENT != 0 && ( $AVERAGE_FROM != 0 || $TOOL_STEPS != 0 ) ) ||
      ! $TEACHER_CPU_VOCAB =~ ^[01]$ ||
      ! $TEACHER_SCOPE =~ ^(full|scheduled)$ ||
      ! $TQ_ACTIVE =~ ^[1-9][0-9]{0,2}$ || $TQ_ACTIVE -gt 256 ||
      ! $TOOL_STEPS =~ ^(0|[1-9][0-9]{0,3})$ || ! $TOOL_SNAPSHOT =~ ^(0|[1-9][0-9]{0,3})$ ||
      $TOOL_SNAPSHOT -gt $TOOL_STEPS || ( $TOOL_STEPS != 0 && $TOOL_SNAPSHOT == 0 ) ||
      ! $TOOL_MIX =~ ^(all|instructions|format|languages|composed|typed|writing|routing|availability)$ || ( $TOOL_MIX != all && $TOOL_STEPS == 0 ) ||
      ( $TOOL_MIX == writing && $TOOL_LITERALS != 0 ) ||
      ! $TOOL_LITERALS =~ ^[01]$ || ( $TOOL_LITERALS == 1 && $TOOL_STEPS == 0 ) ||
      ! $TOOL_LOSS =~ ^(mixed|responses|ce)$ || ( $TOOL_LOSS != mixed && $TOOL_STEPS == 0 ) ||
      ! $TOOL_TARGET =~ ^(all|mlp|attention)$ || ( $TOOL_TARGET != all && $TOOL_STEPS == 0 ) ||
      ! $SCALE_DEVICE =~ ^(cpu|cuda)$ ||
      ! $ROTATION =~ ^(identity|independent)$ || ! $STEPS =~ ^[1-9][0-9]*$ ||
      ! $SNAPSHOT =~ ^[1-9][0-9]*$ ]] ||
      (( SNAPSHOT > STEPS || GENERAL_ONLY_STEPS > STEPS || STRATIFIED_STEPS > STEPS ||
         (STRATIFIED_STEPS && (STRATIFIED_STEPS < 48 || STRATIFIED_STEPS % 16)) )); then
    echo "Invalid rotation, block, reordering, scale device or training schedule" >&2
    exit 2
fi
basis="h$BLOCK"
if [[ $ROTATION == identity ]]; then basis=identity; fi
variant="$basis-$REORDER"
if [[ $TQ_ACTIVE != 172 ]]; then variant+="-k$TQ_ACTIVE"; fi
if [[ $GENERAL_MIX == expanded ]]; then variant+="-expanded"; fi
run_prefix=$variant
QAD_MODE="${QAD_MODE:-standard}"
train_env=()
train_flags=()
case "$QAD_MODE" in
    standard) ;;
    repeat) run_prefix+="-repeat" ;;
    det)
        run_prefix+="-det"
        train_env+=(CUBLAS_WORKSPACE_CONFIG=:4096:8)
        train_flags+=(--deterministic)
        ;;
    *) echo "Invalid QAD_MODE" >&2; exit 2 ;;
esac
if [[ $GENERAL_ONLY_STEPS != 0 ]]; then run_prefix+="-general$GENERAL_ONLY_STEPS"; fi
if [[ $STRATIFIED_STEPS != 0 ]]; then run_prefix+="-stratified$STRATIFIED_STEPS"; fi
candidate="$run_prefix-q$SNAPSHOT"
trained="$WORK/$run_prefix-qad"
tool_root="$WORK/specialization"
printf -v parent_path '%s/step-%05d.safetensors' "$trained" "$SNAPSHOT"
snapshot_path=$parent_path
evidence_opts=()
if [[ $CALIBRATION_PERCENT != 0 ]]; then
    candidate+="-ptq$CALIBRATION_PERCENT"
    if [[ $CALIBRATION_SCOPE != all ]]; then candidate+="-$CALIBRATION_SCOPE"; fi
    snapshot_path="$WORK/scope/$candidate.safetensors"
fi
if [[ $AVERAGE_FROM != 0 ]]; then
    if [[ ! $AVERAGE_FROM =~ ^[1-9][0-9]{0,4}$ || $TOOL_STEPS != 0 || ! $AVERAGE_INTERVAL =~ ^(16|32|64)$ ]] ||
            (( AVERAGE_FROM >= SNAPSHOT || AVERAGE_FROM % AVERAGE_INTERVAL || SNAPSHOT % AVERAGE_INTERVAL ||
               AVERAGE_INTERVAL % ${SAVE_INTERVAL:-64} )); then
        echo "Average distinct saved general checkpoints aligned to AVERAGE_INTERVAL" >&2
        exit 2
    fi
    candidate="$run_prefix-avg$AVERAGE_FROM-$SNAPSHOT"
    if [[ $AVERAGE_INTERVAL != 64 ]]; then candidate+="x$AVERAGE_INTERVAL"; fi
    snapshot_path="$WORK/scope/$candidate.safetensors"
fi
if [[ $TOOL_STEPS != 0 ]]; then
    tool_run="$candidate-tools$TOOL_STEPS"
    if [[ $TOOL_MIX != all ]]; then tool_run+="-$TOOL_MIX"; fi
    if [[ $TOOL_LITERALS == 1 ]]; then tool_run+="-literals"; fi
    if [[ $TOOL_LOSS != mixed ]]; then tool_run+="-$TOOL_LOSS"; fi
    if [[ $TOOL_TARGET != all ]]; then tool_run+="-$TOOL_TARGET"; fi
    candidate="$tool_run-s$TOOL_SNAPSHOT"
    printf -v snapshot_path '%s/%s/step-%05d.safetensors' "$WORK" "$tool_run" "$TOOL_SNAPSHOT"
    evidence_opts=(--tool-run "$tool_run" --parent-step "$SNAPSHOT")
fi
if [[ $GENERAL_ONLY_STEPS != 0 ]]; then evidence_opts+=(--general-only-steps "$GENERAL_ONLY_STEPS"); fi
if [[ $STRATIFIED_STEPS != 0 ]]; then evidence_opts+=(--stratified-steps "$STRATIFIED_STEPS"); fi
if [[ $QAD_MODE != standard ]]; then evidence_opts+=(--qad-mode "$QAD_MODE"); fi
artifact="$WORK/$candidate.gguf"
train_world=2
accum_options=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]; then
    train_world=1
    accum_options=(--accum 2)
fi
results="$WORK/$candidate-results"
overlaps=("$WORK/overlap-full.json" "$WORK/overlap-agent.json" "$WORK/overlap-when.json")
cache_schedule=()
if [[ $TEACHER_SCOPE == scheduled ]]; then
    cache_schedule=(--schedule-dir "$WORK" --through-step "$SNAPSHOT" --global-batch 4
                    --general-only-steps "$GENERAL_ONLY_STEPS")
    if [[ $STRATIFIED_STEPS != 0 ]]; then cache_schedule+=(--stratified-steps "$STRATIFIED_STEPS"); fi
fi
bridge="$RUN/ggml_dequant.so"
source_file="$RUN/admm.gguf"
command_log="$RUN/replay-commands.log"
if (( ! plan )); then
    mkdir -p "$RUN" "$WORK"
    printf '\n# replay invocation\n' >> "$command_log"
fi

run_cmd() {
    if (( plan )); then
        printf '%q ' "$@"
        printf '\n'
    else
        printf '%q ' "$@" >> "$command_log"
        printf '\n' >> "$command_log"
        "$@"
    fi
}

selected_weights() {
    local report="$RUN/$1/selection.json"
    if (( plan )); then
        echo "weights-from-$report"
    else
        python -c 'import json,sys; print(json.load(open(sys.argv[1]))["weights"])' "$report"
    fi
}

fit_stage() {
    local stage="$1" world="$2" input="$3" cache="$4"
    local visible="${CUDA_VISIBLE_DEVICES-0}"
    local batch=2
    if [[ "$stage" == focus-d || "$stage" == uniform-d ]]; then batch=1; fi
    shift 4
    run_cmd torchrun --standalone --nproc_per_node="$world" -m tools.loyal.distill \
        --hf "$BASE" --gguf "$source_file" --teacher "$RUN/$cache" --data "$RUN/$input" \
        --output "$RUN/$stage" --dequant-library "$bridge" --batch "$batch" --save-every 64 --eval-every 64 "$@"
    run_cmd env CUDA_VISIBLE_DEVICES="${visible%%,*}" python -m tools.loyal.selection --run "$RUN/$stage"
}

evaluate_candidate() {
    local visible="${CUDA_VISIBLE_DEVICES-0}" i pid rc=0
    local -a devices queues tasks workers=()
    local -A used=()
    if [[ ${EVAL_PARALLEL:-0} == 1 ]]; then
        IFS=, read -ra devices <<< "$visible"
        case ${#devices[@]} in
            2) queues=("gsm8k when" "ifeval bfcl agent tokens valid-full test-full smoke") ;;
            3) queues=("gsm8k tokens valid-full test-full smoke" "when bfcl" "agent ifeval") ;;
            4) queues=(gsm8k when agent "ifeval bfcl tokens valid-full test-full smoke") ;;
            *) echo "Parallel evaluation requires 2 to 4 visible GPUs" >&2; return 2 ;;
        esac
        for i in "${devices[@]}"; do
            if [[ -z $i || -n ${used[$i]:-} ]]; then
                echo "Missing or repeated GPU identifier" >&2
                return 2
            fi
            used[$i]=1
        done
    else
        devices=("${visible%%,*}")
        queues=("tokens valid-full test-full smoke ifeval bfcl agent gsm8k when")
    fi
    for i in "${!queues[@]}"; do
        read -ra tasks <<< "${queues[i]}"
        local -a cmd=(env CUDA_VISIBLE_DEVICES="${devices[i]}" WHEN_AUDIT_ROOT=experiments/loyal_6gb/results
                      bash tools/loyal/evaluate.sh "$candidate" "$artifact" "${tasks[@]}")
        if (( plan || ${#queues[@]} == 1 )); then
            run_cmd "${cmd[@]}"
        else
            echo "GPU ${devices[i]} ${queues[i]} -> $WORK/$candidate-eval-$i.log"
            run_cmd "${cmd[@]}" > "$WORK/$candidate-eval-$i.log" 2>&1 &
            workers+=("$!")
        fi
    done
    for pid in "${workers[@]}"; do
        wait "$pid" || rc=$?
    done
    return "$rc"
}

for step in "$@"; do
    echo "[$step]"
    case "$step" in
        runtime)
            run_cmd bash tools/loyal/build_runtime.sh "$RUN" "$RUNTIME_PATCH"
            ;;
        inputs)
            run_cmd python -m tools.loyal.fetch --root "$RUN" --groups data ifeval bfcl arc gsm8k agent when
            run_cmd python -m tools.loyal.prepare_data --hf "$BASE" --data "$RUN/data"
            if [[ $GENERAL_MIX == expanded ]]; then
                run_cmd python -m tools.loyal.fetch --root "$RUN" --groups more
                run_cmd python -m tools.loyal.expand --hf "$BASE" --data "$RUN/data" --output "$RUN/extension" --pool
            fi
            run_cmd python -m tools.loyal.agent --hf "$BASE" --data "$RUN/agent-inputs" --audit --output "$RUN/agent-audit.json"
            ;;
        overlaps)
            opts=(--hf "$BASE" --train "$RUN/data/train.npy" --locate-blocks)
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --data "$RUN/data" --gsm8k --output "${overlaps[0]}"
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --data "$RUN/agent-inputs" --agent-only --output "${overlaps[1]}"
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --data "$RUN/agent-inputs" --when-only --output "${overlaps[2]}"
            ;;
        float)
            run_cmd python "$RUN/llama.cpp/convert_hf_to_gguf.py" "$BASE" --outfile "$RUN/bf16.gguf" --outtype bf16 --no-mtp
            run_cmd python -m tools.loyal.audit_base --hf "$BASE" --gguf "$RUN/bf16.gguf" --output "$WORK/bf16.json"
            run_cmd python -m tools.loyal.collect --hf "$BASE" --tokens "$RUN/data/train.npy" \
                --output "$RUN/moments" --count 128 --length 2048 --batch 4
            ;;
        audit-teacher)
            run_cmd python -m tools.loyal.audit_cache --hf "$BASE" --root "$RUN" --stages 1 "${cache_schedule[@]}"
            ;;
        tool-inputs)
            run_cmd python -m tools.loyal.fetch --root "$tool_root" --groups more specialize
            # Only corpus stream offsets are needed to resume at instruction 14720.
            for part in data extended continuation; do
                run_cmd mkdir -p "$tool_root/$part"
                run_cmd cp "experiments/loyal_6gb/results/$part/blocks.json" "$tool_root/$part/blocks.json"
            done
            options=()
            if [[ $TOOL_MIX =~ ^(format|languages|composed|typed|writing|routing|availability)$ ]]; then options+=(--format-practice "$RUN/data"); fi
            if [[ $TOOL_MIX =~ ^(languages|composed|typed|writing|routing|availability)$ ]]; then
                run_cmd python -m tools.loyal.fetch --root "$tool_root" --groups languages
                options+=(--language-practice)
            fi
            if [[ $TOOL_MIX =~ ^(composed|typed|writing|routing|availability)$ ]]; then options+=(--composed-practice); fi
            if [[ $TOOL_MIX =~ ^(typed|writing|routing|availability)$ ]]; then options+=(--typed-tools); fi
            if [[ $TOOL_MIX == routing ]]; then options+=(--routing-practice); fi
            if [[ $TOOL_MIX == availability ]]; then options+=(--availability-practice); fi
            run_cmd python -m tools.loyal.focus_data --root "$tool_root" --hf "$BASE" --output "$tool_root/focus" "${options[@]}"
            ;;
        tool-audit)
            opts=(--hf "$BASE" --train "$tool_root/focus/train.npy" --locate-blocks)
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --data "$RUN/data" --gsm8k \
                --output "$tool_root/focus/overlap-full.json"
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --data "$RUN/agent-inputs" --agent-only \
                --output "$tool_root/focus/overlap-agent.json"
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --data "$RUN/agent-inputs" --when-only \
                --output "$tool_root/focus/overlap-when.json"
            run_cmd python -m tools.loyal.text_overlap --data "$tool_root/focus" \
                --train "$RUN/data/train.npy" "$tool_root/focus/train.npy" --output "$tool_root/focus/text-overlap.json"
            run_cmd python -m tools.loyal.audit_focus --root "$tool_root" --hf "$BASE" \
                --general-training "$RUN/data/train.npy"
            ;;
        tool-teacher)
            run_cmd python -m torch.distributed.run --standalone --nproc_per_node="$train_world" -m tools.loyal.teacher \
                --hf "$BASE" --data "$tool_root/focus" --output "$tool_root/teacher-focus" --batch 1 "${focus_teacher_options[@]}"
            ;;
        audit-tool-teacher)
            run_cmd python -m tools.loyal.audit_cache --root "$tool_root" --hf "$BASE" --focus-only
            ;;
        tool-distill)
            options=("${train_flags[@]}")
            if [[ ${RESUME:-0} == 1 ]]; then options+=(--resume); fi
            if [[ $TOOL_MIX == instructions ]]; then options+=(--instruction-batches); fi
            if [[ $TOOL_MIX == format ]]; then options+=(--format-curriculum); fi
            if [[ $TOOL_MIX == languages ]]; then options+=(--language-curriculum); fi
            if [[ $TOOL_MIX == composed ]]; then options+=(--composed-curriculum); fi
            if [[ $TOOL_MIX == typed ]]; then options+=(--typed-curriculum); fi
            if [[ $TOOL_MIX == writing ]]; then options+=(--typed-curriculum --writing-batches); fi
            if [[ $TOOL_MIX == routing ]]; then options+=(--routing-curriculum); fi
            if [[ $TOOL_MIX == availability ]]; then options+=(--availability-curriculum); fi
            if [[ $TOOL_LITERALS == 1 ]]; then options+=(--literal-loss); fi
            if [[ $TOOL_LOSS == responses ]]; then options+=(--response-loss); fi
            if [[ $TOOL_LOSS == ce ]]; then options+=(--assistant-ce); fi
            if [[ $TOOL_TARGET != all ]]; then options+=(--tool-target "$TOOL_TARGET"); fi
            run_cmd env OMP_NUM_THREADS=1 "${train_env[@]}" python -m torch.distributed.run --standalone --nproc_per_node="$train_world" \
                -m tools.loyal.distill --hf "$BASE" --gguf "$WORK/$variant.gguf" --init "$parent_path" \
                --data "$tool_root/focus" --teacher "$tool_root/teacher-focus" --focused \
                --dequant-library "$bridge" --output "$WORK/$tool_run" --steps "$TOOL_STEPS" \
                --batch 1 "${accum_options[@]}" --lr .00055 --warmup 16 --floor .10 --save-every "${SAVE_INTERVAL:-32}" --eval-every 32 \
                --stop-after "$TOOL_SNAPSHOT" --exclude-overlaps "$tool_root/focus"/overlap-{full,agent,when}.json \
                "${options[@]}"
            ;;
        top)
            run_cmd python -m tools.loyal.quantize --hf "$BASE" --layout "$RUN/bf16.gguf" --output "$WORK/$basis-top.gguf" \
                --ggml-base "$RUN/runtime/bin/libggml-base.so" --workers 20 --rotation "$ROTATION" --block "$BLOCK"
            ;;
        fit)
            run_cmd python -m tools.loyal.calibrate --hf "$BASE" --moments "$RUN/moments" --baseline "$WORK/$basis-top.gguf" \
                --output "$WORK/$variant.gguf" --iterations 20 --penalty 0.85 --damping 0.02 \
                --rotation "$ROTATION" --block "$BLOCK" --reorder "$REORDER" --active "$TQ_ACTIVE"
            run_cmd python -m tools.loyal.metrics --hf "$BASE" --gguf "$WORK/$variant.gguf" --teacher "$RUN/teacher" \
                --data "$RUN/data" --dequant-library "$bridge" --split dev --output "$WORK/$variant-dev.json"
            ;;
        distill)
            options=("${train_flags[@]}")
            if [[ $GENERAL_MIX == expanded ]]; then options+=(--expanded-training); fi
            if [[ $GENERAL_ONLY_STEPS != 0 ]]; then options+=(--general-only-steps "$GENERAL_ONLY_STEPS"); fi
            if [[ $STRATIFIED_STEPS != 0 ]]; then options+=(--stratified-steps "$STRATIFIED_STEPS"); fi
            if [[ "${RESUME:-0}" == 1 ]]; then options+=(--resume); fi
            run_cmd env OMP_NUM_THREADS=1 "${train_env[@]}" python -m torch.distributed.run --standalone --nproc_per_node="$train_world" \
                -m tools.loyal.distill --hf "$BASE" --gguf "$WORK/$variant.gguf" --teacher "$RUN/teacher" \
                --data "$RUN/data" --dequant-library "$bridge" --output "$trained" --steps "$STEPS" \
                --batch 2 "${accum_options[@]}" --lr .003 --warmup 16 --save-every "${SAVE_INTERVAL:-64}" --eval-every "$GENERAL_EVAL_INTERVAL" --stop-after "$SNAPSHOT" \
                --exclude-overlaps "${overlaps[@]}" "${options[@]}"
            ;;
        freeze)
            if [[ $CALIBRATION_PERCENT != 0 ]]; then
                printf -v alpha '0.%02d' "$CALIBRATION_PERCENT"
                opts=(--source "$WORK/$variant.gguf" --base "$parent_path" --alpha "$alpha" --output "$snapshot_path")
                if [[ $CALIBRATION_SCOPE != all ]]; then opts+=(--scope "$CALIBRATION_SCOPE"); fi
                run_cmd python -m tools.loyal.mix_scales "${opts[@]}"
                run_cmd python -m tools.loyal.mix_scales "${opts[@]}" --verify-only
            fi
            if [[ $AVERAGE_FROM != 0 ]]; then
                snapshots=()
                for ((i=AVERAGE_FROM; i<=SNAPSHOT; i+=AVERAGE_INTERVAL)); do
                    printf -v file '%s/step-%05d.safetensors' "$trained" "$i"
                    snapshots+=("$file")
                done
                opts=(--snapshots "${snapshots[@]}" --output "$snapshot_path")
                run_cmd python -m tools.loyal.average "${opts[@]}"
                run_cmd python -m tools.loyal.average "${opts[@]}" --verify-only
            fi
            if [[ $TOOL_TARGET != all ]]; then
                run_cmd python -m tools.loyal.scale_scope --parent "$parent_path" --candidate "$snapshot_path" \
                    --scope "$TOOL_TARGET" --output "$WORK/$candidate-scope.json"
            fi
            opts=(--source "$WORK/$variant.gguf" --scales "$snapshot_path" --output "$artifact"
                  --scale-device "$SCALE_DEVICE" --name "Asteria T$TQ_ACTIVE-Q")
            run_cmd python -m tools.loyal.freeze "${opts[@]}"
            run_cmd python -m tools.loyal.freeze "${opts[@]}" --verify-only
            ;;
        verify-model)
            run_cmd python -m tools.qwen3_5.verify_gguf --gguf "$artifact" --config "$BASE" --audit-only
            run_cmd python -m tools.loyal.verify_blocks --model "$artifact" \
                --output "$WORK/$candidate-blocks.json" --dequant-library "$bridge" --active "$TQ_ACTIVE"
            ;;
        verify-dev)
            visible="${CUDA_VISIBLE_DEVICES-0}"
            for tag in "$variant" "$candidate"; do
                run_cmd env CUDA_VISIBLE_DEVICES="${visible%%,*}" python -m tools.loyal.metrics --hf "$BASE" \
                    --gguf "$WORK/$tag.gguf" --teacher "$RUN/teacher" --data "$RUN/data" --dequant-library "$bridge" \
                    --split dev --batch 2 --output "$WORK/$tag-dev-b2.json"
            done
            if [[ $TOOL_STEPS != 0 ]]; then
                run_cmd env CUDA_VISIBLE_DEVICES="${visible%%,*}" python -m tools.loyal.metrics --hf "$BASE" \
                    --gguf "$artifact" --teacher "$tool_root/teacher-focus" --data "$tool_root/focus" \
                    --dequant-library "$bridge" --split dev --batch 1 --focused --output "$WORK/$candidate-focus-dev.json"
            fi
            ;;
        oracle)
            target="$WORK/oracle/$candidate"
            run_cmd mkdir -p "$target"
            run_cmd env CUDA_VISIBLE_DEVICES= "$RUN/llama_reference" "$artifact" \
                '请用一句话介绍上海，并解释黄浦江在这座城市中的作用。' "$target/zh" 24
            run_cmd env CUDA_VISIBLE_DEVICES= "$RUN/llama_reference" "$artifact" \
                'A farmer has three apple trees. Each tree produces twelve apples. How many apples are there in total?' "$target/en" 24
            run_cmd env CUDA_VISIBLE_DEVICES= python -m tools.qwen3_5.verify_gguf --gguf "$artifact" \
                --reference "$target/zh" --reference "$target/en" --dequant-library "$bridge" \
                --dtype float32 --device cpu --threads 24 --output "$target/report.json"
            ;;
        recipe)
            options=()
            if [[ $REORDER != none ]]; then
                options+=(--calibration "$WORK/$variant.json" --moments "$RUN/moments")
            fi
            opts=(--hf "$BASE" --ggml-base "$RUN/runtime/bin/libggml-base.so" --workers 16)
            run_cmd env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 python -m tools.loyal.recipe pack "${opts[@]}" \
                --input "$artifact" --output "$WORK/$candidate.recipe.zip" --active "$TQ_ACTIVE" "${options[@]}"
            run_cmd env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 python -m tools.loyal.recipe restore "${opts[@]}" \
                --input "$WORK/$candidate.recipe.zip" --output "$WORK/$candidate.rebuilt.gguf"
            run_cmd cmp "$artifact" "$WORK/$candidate.rebuilt.gguf"
            ;;
        evaluate-model)
            evaluate_candidate
            ;;
        evidence)
            run_cmd python -m tools.loyal.evidence --root "$RUN" --work "$WORK" --variant "$variant" \
                --candidate "$candidate" --output "$results" "${evidence_opts[@]}"
            ;;
        accept|pair-model|align-model)
            if [[ $step != align-model ]]; then
                run_cmd python -m tools.loyal.paired_eval --root "$RUN" --candidate "$candidate" --model "$artifact" --output "$results"
            fi
            if [[ $step != pair-model ]]; then
                if [[ $step == align-model ]]; then
                    run_cmd python -m tools.loyal.paired_eval --verify-results "$results"
                fi
                run_cmd python -m tools.loyal.reproduce align --summary "$results/summary.json" \
                    --candidate "$candidate" --reference loyal --output "$results/alignment.json"
            fi
            ;;
        control-tasks)
            visible="${CUDA_VISIBLE_DEVICES-0}"
            run_cmd env CUDA_VISIBLE_DEVICES="${visible%%,*}" WHEN_AUDIT_ROOT=experiments/loyal_6gb/results \
                bash tools/loyal/evaluate.sh "$variant" "$WORK/$variant.gguf" tokens valid-full test-full smoke agent bfcl when
            ;;
        recovery)
            run_cmd python -m tools.loyal.tool_recovery --root "$RUN" --results "$results" \
                --before "$WORK/$variant.gguf" --output "$results/recovery"
            run_cmd python -m tools.loyal.tool_recovery --verify-results "$results"
            run_cmd python -m tools.loyal.argument_audit --root "$RUN" --tags "$variant" "$candidate" \
                --output "$results/recovery/arguments.json"
            ;;
        heldout)
            visible="${CUDA_VISIBLE_DEVICES-0}"
            pools=("$RUN/data/train.npy")
            histories=("$trained/train.jsonl")
            checkpoints=("$SNAPSHOT")
            if [[ $TOOL_STEPS != 0 ]]; then
                pools+=("$tool_root/focus/train.npy")
                histories+=("$WORK/$tool_run/train.jsonl")
                checkpoints+=("$TOOL_SNAPSHOT")
            fi
            target="$results/heldout"
            run_cmd python -m tools.loyal.text_overlap --hf "$BASE" --data "$RUN/data" --train "${pools[@]}" \
                --history "${histories[@]}" --steps "${checkpoints[@]}" --output "$target/text-overlap.json"
            for split in dev test; do
                for tag in "$variant" "$candidate"; do
                    run_cmd env CUDA_VISIBLE_DEVICES="${visible%%,*}" python -m tools.loyal.metrics --hf "$BASE" \
                        --gguf "$WORK/$tag.gguf" --teacher "$RUN/teacher" --data "$RUN/data" --dequant-library "$bridge" \
                        --split "$split" --batch 2 --overlap "$target/text-overlap.json" --training "${pools[@]}" \
                        --output "$target/$tag-$split.json"
                done
            done
            run_cmd python -m tools.loyal.heldout --results "$results" --root "$RUN"
            run_cmd python -m tools.loyal.heldout --results "$results" --verify
            ;;
        data)
            run_cmd python -m tools.loyal.fetch --root "$RUN" --groups data more ifeval bfcl arc gsm8k ceval
            run_cmd python -m tools.loyal.prepare_data --hf "$BASE" --data "$RUN/data"
            run_cmd python -m tools.loyal.expand --hf "$BASE" --data "$RUN/data" --output "$RUN/extended"
            run_cmd python -m tools.loyal.expand --hf "$BASE" --data "$RUN/data" --after "$RUN/extended" \
                --output "$RUN/continuation"
            previous=()
            for part in data extended continuation; do
                opts=(--hf "$BASE" --data "$RUN/data" --train "$RUN/$part/train.npy" --previous "${previous[@]}")
                run_cmd python -m tools.loyal.overlap "${opts[@]}" --gsm8k --output "$RUN/$part/overlap-full.json"
                run_cmd python -m tools.loyal.overlap "${opts[@]}" --ceval-only --output "$RUN/$part/overlap-ceval.json"
                previous+=("$RUN/$part/train.npy")
            done
            run_cmd python -m tools.loyal.text_overlap --hf "$BASE" --data "$RUN/data" --train "${previous[@]}" \
                --output "$RUN/text-overlap.json"
            ;;
        focus-data)
            run_cmd python -m tools.loyal.fetch --root "$RUN" --groups agent specialize when
            run_cmd python -m tools.loyal.agent --hf "$BASE" --data "$RUN/agent-inputs" --audit --output "$RUN/agent-audit.json"
            run_cmd python -m tools.loyal.focus_data --hf "$BASE" --root "$RUN" --output "$RUN/focus"
            opts=(--hf "$BASE" --data "$RUN/data" --train "$RUN/focus/train.npy")
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --gsm8k --output "$RUN/focus/overlap-full.json"
            run_cmd python -m tools.loyal.overlap "${opts[@]}" --ceval-only --output "$RUN/focus/overlap-ceval.json"
            for part in data extended continuation focus; do
                run_cmd python -m tools.loyal.overlap --hf "$BASE" --data "$RUN/agent-inputs" --agent-only \
                    --train "$RUN/$part/train.npy" --output "$RUN/$part/overlap-agent.json"
                run_cmd python -m tools.loyal.overlap --hf "$BASE" --data "$RUN/agent-inputs" --when-only \
                    --train "$RUN/$part/train.npy" --output "$RUN/$part/overlap-when.json"
            done
            run_cmd python -m tools.loyal.text_overlap --hf "$BASE" --data "$RUN/data" \
                --train "$RUN/data/train.npy" "$RUN/extended/train.npy" "$RUN/continuation/train.npy" "$RUN/focus/train.npy" \
                --output "$RUN/text-overlap.json"
            run_cmd python -m tools.loyal.text_overlap --data "$RUN/focus" \
                --train "$RUN/data/train.npy" "$RUN/extended/train.npy" "$RUN/continuation/train.npy" "$RUN/focus/train.npy" \
                --output "$RUN/focus/text-overlap.json"
            run_cmd python -m tools.loyal.audit_focus --root "$RUN" --hf "$BASE"
            ;;
        calibrate)
            run_cmd python "$RUN/llama.cpp/convert_hf_to_gguf.py" "$BASE" --outfile "$RUN/bf16.gguf" --outtype bf16 --no-mtp
            run_cmd python -m tools.loyal.audit_base --hf "$BASE" --gguf "$RUN/bf16.gguf" --output "$RUN/bf16.json"
            run_cmd python -m tools.loyal.quantize --hf "$BASE" --layout "$RUN/bf16.gguf" --output "$RUN/top172.gguf" \
                --ggml-base "$RUN/runtime/bin/libggml-base.so" --workers 20 --rotation "$ROTATION" --block "$BLOCK"
            run_cmd python -m tools.loyal.collect --hf "$BASE" --tokens "$RUN/data/train.npy" \
                --output "$RUN/moments" --count 128 --length 2048 --batch 4
            opts=(--hf "$BASE" --moments "$RUN/moments" --baseline "$RUN/top172.gguf"
                  --output "$source_file" --iterations 20 --penalty 0.85 --damping 0.02
                  --rotation "$ROTATION" --block "$BLOCK" --reorder "$REORDER")
            run_cmd torchrun --standalone --nproc_per_node=2 -m tools.loyal.calibrate "${opts[@]}"
            run_cmd python -m tools.loyal.calibrate "${opts[@]}" --merge-only
            ;;
        teacher-a)
            run_cmd torchrun --standalone --nproc_per_node="$train_world" -m tools.loyal.teacher \
                --hf "$BASE" --data "$RUN/data" --output "$RUN/teacher" --batch 4 "${teacher_options[@]}" "${cache_schedule[@]}"
            ;;
        teacher-b)
            run_cmd python -m tools.loyal.teacher --hf "$BASE" --data "$RUN/extended" \
                --output "$RUN/teacher-extended" --batch 4
            ;;
        teacher-c)
            run_cmd torchrun --standalone --nproc_per_node=4 -m tools.loyal.teacher \
                --hf "$BASE" --data "$RUN/continuation" --output "$RUN/teacher-continuation" --batch 4
            ;;
        teacher-d)
            run_cmd torchrun --standalone --nproc_per_node=4 -m tools.loyal.teacher \
                --hf "$BASE" --data "$RUN/focus" --output "$RUN/teacher-focus" --batch 1
            run_cmd python -m tools.loyal.audit_cache --root "$RUN" --hf "$BASE" --stages 4
            ;;
        scale-a)
            fit_stage scale-a 2 data teacher --lr .003 --warmup 16
            ;;
        extend)
            init=$(selected_weights scale-a)
            fit_stage extend 4 extended teacher-extended --lr .0016 --warmup 16 --init "$init"
            ;;
        continue-c)
            init=$(selected_weights extend)
            fit_stage continue-c 4 continuation teacher-continuation --lr .0011 --warmup 32 --floor .10 --init "$init"
            ;;
        focus-d|uniform-d)
            init=$(selected_weights continue-c)
            options=()
            if [[ "$step" == uniform-d ]]; then options=(--uniform-kl); fi
            fit_stage "$step" 4 focus teacher-focus --lr .00055 --warmup 16 --floor .10 --init "$init" \
                --focused "${options[@]}"
            ;;
        publish|agent-publish)
            parent=continue-c
            tag=student
            if [[ "$step" == agent-publish ]]; then parent=focus-d; tag=agent; fi
            init=$(selected_weights "$parent")
            opts=(--source "$source_file" --scales "$init" --output "$RUN/$tag.gguf")
            run_cmd python -m tools.loyal.freeze "${opts[@]}"
            run_cmd python -m tools.loyal.freeze "${opts[@]}" --verify-only
            run_cmd python -m tools.loyal.verify_blocks --model "$RUN/$tag.gguf" \
                --output "$RUN/$tag-blocks.json" --dequant-library "$bridge"
            ;;
    esac
done
