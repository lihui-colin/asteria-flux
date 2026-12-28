#!/usr/bin/env bash
# Reproduce the H1024 runs from Qwen BF16 on physical devices 2 and 3.
set -euo pipefail
cd "$(dirname "$0")/../.."
usage() {
    echo "Usage: BASE=/path/to/Qwen3.8-27B [OUT=/path/to/new-run] bash tools/loyal/from_bf16.sh plan|train [qN|qN-ptqP|generalA-qN|avgA-B|typed32|typed64|typed96|typed128|routing128|availability128]"
    echo "qN stops the 2048-step general schedule at step N (1 to 2048, default q256)."
    echo "qN-ptqP retains P percent of the initial log scales in the exported model (1 to 99)."
    echo "Use qN-ptqP-mlp or qN-ptqP-attention to apply this only to the selected projections."
    echo "qN-writingS adds S writing batches from the 64-step response schedule (8, 16, 32 or 64)."
    echo "Append -typedS to qN, generalA-qN or stratifiedA-qN for S steps of typed tool recovery (4, 6, 8, 16, 32, 64, 96 or 128)."
    echo "Append -mixed after -typedS to include context KL and increase the teacher weight on replies."
    echo "Append -mlp or -attention last to restrict updates during tool recovery."
    echo "avgA-B averages the general checkpoints every 64 steps from A through B. Append x16 or x32 for closer intervals."
    echo "generalA-qN skips dedicated tool batches for the first A steps and exports step N."
    echo "stratifiedA-qN keeps the first 32 steps, then uses 16-step domain quotas through A and exports step N."
    echo "Set TEACHER_SCOPE=scheduled to cache only the general training shards used by this profile."
    echo "Set GENERAL_EVAL_INTERVAL=16 for more frequent general validation (default 64)."
    echo "Prefix a profile with det- for deterministic PyTorch training, or repeat- for a separate ordinary rerun."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 1 || $# > 2 )) || [[ $1 != plan && $1 != train ]]; then usage >&2; exit 2; fi
profile="${2:-q256}"
unset REF RESUME SPLITS WHEN_AUDIT_ROOT FOCUS_TEACHER_SOURCE
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 EVAL_PARALLEL=1
export BASE="${BASE:-data/models/Qwen/Qwen3.8-27B}"
export WORK="${OUT:-$PWD/output/replay-h1024-$profile}"
export RUN="$WORK/cache"
export ROTATION=independent REORDER=balanced BLOCK=1024 TQ_ACTIVE=172 SCALE_DEVICE=cuda
export GENERAL_MIX=expanded GENERAL_ONLY_STEPS=0 STRATIFIED_STEPS=0 STEPS=2048 SNAPSHOT=256 TEACHER_CPU_VOCAB=1 SAVE_INTERVAL=16 AVERAGE_FROM=0
export AVERAGE_INTERVAL=64
export CALIBRATION_PERCENT=0 CALIBRATION_SCOPE=all
export QAD_MODE=standard
case "$profile" in
    det-*|repeat-*) export QAD_MODE="${profile%%-*}"; profile="${profile#*-}" ;;
esac
export TOOL_STEPS=0 TOOL_SNAPSHOT=0 TOOL_MIX=all TOOL_LITERALS=0 TOOL_LOSS=mixed TOOL_TARGET=all
case "$profile" in
    typed32|typed64|typed96|typed128) profile="q256-$profile" ;;
esac
# Parse the recovery length separately. The general profile below still validates
# the parent and supplies its own data selection and teacher shard schedule.
if [[ $profile =~ ^(.*q[0-9]+)-typed(4|6|8|16|32|64|96|128)(-mixed)?(-(mlp|attention))?$ ]]; then
    profile="${BASH_REMATCH[1]}"
    export TOOL_STEPS=128 TOOL_SNAPSHOT="${BASH_REMATCH[2]}" TOOL_MIX=typed
    export TOOL_TARGET="${BASH_REMATCH[5]:-all}"
    export TOOL_LITERALS=1 TOOL_LOSS=responses SAVE_INTERVAL=8
    if [[ -n ${BASH_REMATCH[3]} ]]; then export TOOL_LOSS=mixed; fi
fi
case "$profile" in
    q*-writing*)
        if [[ ! $profile =~ ^q([1-9][0-9]{0,3})-writing(8|16|32|64)$ ]]; then usage >&2; exit 2; fi
        export SNAPSHOT="${BASH_REMATCH[1]}" TOOL_SNAPSHOT="${BASH_REMATCH[2]}"
        if (( SNAPSHOT > STEPS )); then usage >&2; exit 2; fi
        export TOOL_STEPS=64 TOOL_MIX=writing TOOL_LOSS=responses SAVE_INTERVAL=8
        ;;
    q*-ptq*)
        if [[ ! $profile =~ ^q([1-9][0-9]{0,3})-ptq([1-9][0-9]?)(-(mlp|attention))?$ ]]; then usage >&2; exit 2; fi
        export SNAPSHOT="${BASH_REMATCH[1]}" CALIBRATION_PERCENT="${BASH_REMATCH[2]}"
        export CALIBRATION_SCOPE="${BASH_REMATCH[4]:-all}"
        if (( SNAPSHOT > STEPS )); then usage >&2; exit 2; fi
        ;;
    q*)
        n="${profile#q}"
        if [[ ! $n =~ ^[1-9][0-9]{0,3}$ ]] || (( n > STEPS )); then usage >&2; exit 2; fi
        export SNAPSHOT="$n"
        ;;
    stratified*)
        if [[ ! $profile =~ ^stratified([1-9][0-9]{0,3})-q([1-9][0-9]{0,3})$ ]]; then usage >&2; exit 2; fi
        export STRATIFIED_STEPS="${BASH_REMATCH[1]}" SNAPSHOT="${BASH_REMATCH[2]}"
        if (( STRATIFIED_STEPS < 48 || STRATIFIED_STEPS % 16 || STRATIFIED_STEPS > STEPS || SNAPSHOT > STEPS )); then
            usage >&2; exit 2
        fi
        ;;
    general*)
        if [[ ! $profile =~ ^general([1-9][0-9]{0,3})-q([1-9][0-9]{0,3})$ ]]; then usage >&2; exit 2; fi
        export GENERAL_ONLY_STEPS="${BASH_REMATCH[1]}" SNAPSHOT="${BASH_REMATCH[2]}"
        if (( GENERAL_ONLY_STEPS > STEPS || SNAPSHOT > STEPS )); then usage >&2; exit 2; fi
        ;;
    avg*)
        if [[ ! $profile =~ ^avg([1-9][0-9]{0,3})-([1-9][0-9]{0,3})(x(16|32))?$ ]]; then usage >&2; exit 2; fi
        export AVERAGE_FROM="${BASH_REMATCH[1]}" SNAPSHOT="${BASH_REMATCH[2]}" AVERAGE_INTERVAL="${BASH_REMATCH[4]:-64}"
        if (( AVERAGE_FROM >= SNAPSHOT || SNAPSHOT > STEPS || AVERAGE_FROM % AVERAGE_INTERVAL || SNAPSHOT % AVERAGE_INTERVAL )); then
            usage >&2; exit 2
        fi
        ;;
    routing128|availability128)
        export TOOL_STEPS=128 TOOL_SNAPSHOT="${profile//[!0-9]/}" TOOL_MIX="${profile//[0-9]/}"
        export TOOL_LITERALS=1 TOOL_LOSS=responses SAVE_INTERVAL=8
        ;;
    *) usage >&2; exit 2 ;;
esac
printf 'CUDA_DEVICE_ORDER=%s CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_DEVICE_ORDER" "$CUDA_VISIBLE_DEVICES"
exec python -m tools.loyal.reproduce "$1" --stages independent-full
