#!/bin/bash
# Submits every job of the project (our attack and the external attacks of EXTERNAL.md), each step waiting for the
# steps it needs. Run it on a login node, after setup.sh and external/setup.sh:
#   ./slurm/submit_all.sh            # print what would be submitted, submit nothing
#   ./slurm/submit_all.sh --submit
# Steps that are already finished are skipped, so after a failure or a timeout: fix it if needed, cancel the jobs
# still waiting (scancel), and run this script again.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "${1:-}" = --submit ] && SUBMIT=1 || SUBMIT=0
mkdir -p logs

NAMES=(KGW Unigram Unbiased DIP SynthID EXPEdit ITSEdit SEMSTAMP SIR)   # same order as in the sbatch scripts
ALL="0 1 2 3 4 5 6 7 8"
N_TEST=500                                   # N_WATERMARKED in common.py
X=out/external

lines() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }

todo() {    # todo <indices> <test, with $N = watermarker>: the indices whose test fails, i.e. not finished yet
    local out=() i
    for i in $1; do N=${NAMES[$i]}; eval "$2" || out+=("$i"); done
    echo "${out[*]}"
}

after() {   # after <job ids...>: the ids joined with ":" (empty ones dropped)
    local IFS=:; local ids=($*); echo "${ids[*]}"
}

submit() {  # submit <script> <indices> <gpus> <ids to wait for> <script arguments...>: prints the new job ids
    local script=$1 indices=$2 gpus=$3 wait=$4 i; shift 4
    [ -z "$indices" ] && return 0
    local dep=() normal=() heavy=() ids=()
    [ -n "$wait" ] && dep=(--dependency=afterok:"$wait")
    # EXPEdit and ITSEdit detection uses all cores: 32 CPUs where a step runs detection
    for i in $indices; do
        if [[ $i = [56] && ! " $* " =~ \ (train|data|train-texts)\  ]]; then heavy+=("$i"); else normal+=("$i"); fi
    done
    for group in normal heavy; do
        local -n list=$group
        [ ${#list[@]} -eq 0 ] && continue
        local cpus=(); [ $group = heavy ] && cpus=(--cpus-per-task=32)
        local cmd=(sbatch --parsable --array="$(IFS=,; echo "${list[*]}")" --gres=gpu:"$gpus" "${cpus[@]}"
                   "${dep[@]}" "$script" "$@")
        echo "${cmd[*]}" >&2
        if [ $SUBMIT = 1 ]; then ids+=("$("${cmd[@]}")"); else ids+=("DRYRUN$RANDOM"); fi
    done
    after "${ids[@]}"
}

ext() {     # ext <attack> <indices> <gpus> <ids to wait for>: an attack stage, then detection and metrics
    submit slurm/external.sbatch "$(todo "$2" "[ -f $X/$1/summary/\$N.csv ]")" "$3" "$4" "$1"
}

trained() { # trained <attack> <file in the trained model folder>: test that the model (or the attack) is finished
    echo "[ -f $X/$1/work/\$N/model/$2 ] || [ -f $X/$1/summary/\$N.csv ]"
}

# 1. Watermarked texts and thresholds (all later steps need them), and training texts for the external attacks
BASE=$(submit slurm/external.sbatch "$(todo "$ALL" \
    '[ -f out/thresholds/$N.json ] && [ $(lines out/watermarked/$N.jsonl) -ge $N_TEST ]')" 1 "" base)
TEXTS_BIG=$(submit slurm/external.sbatch "$(todo "0 1" '[ $(lines out/train/$N.jsonl) -ge 200000 ]')" \
    1 "" train-texts 200000)                                                   # KGW, Unigram: B4 and WS
TEXTS_SMALL=$(submit slurm/external.sbatch "$(todo "2 3 4 5 6 7 8" '[ $(lines out/train/$N.jsonl) -ge 120 ]')" \
    1 "" train-texts 120)                                                      # the others: RLCracker

# 2. Our attack (slurm/job.sbatch: its generation and calibration steps find their outputs and skip)
submit slurm/job.sbatch "$(todo "$ALL" '[ -f out/summary/$N.csv ]')" 1 "$BASE" > /dev/null

# 3. External attacks without training
for attack in DIPPER-20 DIPPER-40 DIPPER-60 SIRA BIRA; do ext $attack "$ALL" 1 "$BASE" > /dev/null; done
ext TSAPA "$ALL" 2 "$BASE" > /dev/null
ext SCTS "0 1" 1 "$BASE" > /dev/null
ext Pang "0 1" 1 "$BASE" > /dev/null
ext De-mark "0 3" 1 "$BASE" > /dev/null
ext Smoothing "0 1 3 8" 1 "$BASE" > /dev/null
ext WS "0 1" 1 "$(after "$BASE" "$TEXTS_BIG")" > /dev/null

# 4. External attacks with training: each stage waits for the previous one
TRAIN_BIG=$(submit slurm/external.sbatch "$(todo "0 1" "$(trained RLCracker config.json)")" 4 "$TEXTS_BIG" \
    RLCracker train)
TRAIN_SMALL=$(submit slurm/external.sbatch "$(todo "2 3 4 5 6 7 8" "$(trained RLCracker config.json)")" 4 \
    "$TEXTS_SMALL" RLCracker train)
TRAIN=$(after "$TRAIN_BIG" "$TRAIN_SMALL")
ext RLCracker "$ALL" 1 "$(after "$BASE" "$TRAIN")" > /dev/null

ADAPTIVE="0 1 2 3 4 5 6 8"                                                    # not SEMSTAMP
DATA=$(submit slurm/external.sbatch "$(todo "$ADAPTIVE" \
    "$(trained Adaptive adapter_config.json) || [ \$(ls $X/Adaptive/work/\$N/results/\${N}_edit*.tsv 2>/dev/null | wc -l) -eq 32 ]")" \
    4 "" Adaptive data)
TRAIN=$(submit slurm/external.sbatch "$(todo "$ADAPTIVE" "$(trained Adaptive adapter_config.json)")" 4 "$DATA" \
    Adaptive train)
ext Adaptive "$ADAPTIVE" 1 "$(after "$BASE" "$TRAIN")" > /dev/null

TRAIN=$(submit slurm/external.sbatch "$(todo "0 1" "$(trained B4 config.json)")" 4 "$TEXTS_BIG" B4 train)
ext B4 "0 1" 2 "$(after "$BASE" "$TRAIN")" > /dev/null

[ $SUBMIT = 1 ] && echo "submitted; check with: squeue --me" || echo "dry run: add --submit to submit these jobs"
