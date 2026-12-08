#!/bin/bash
# Submits every job of the project (our attack and the external attacks of EXTERNAL.md), each step waiting for the
# steps it needs. Run it on a login node, after setup.sh and external/setup.sh:
#   ./slurm/submit_all.sh            # print what would be submitted, submit nothing
#   ./slurm/submit_all.sh --submit
# Steps that are already finished are skipped, so after a failure or a timeout: fix it if needed, cancel the jobs
# still waiting (scancel), and run this script again. Every step resumes, including the 100,000 training texts,
# which may need more than one 24 h job for the slower watermarkers.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "${1:-}" = --submit ] && SUBMIT=1 || SUBMIT=0
mkdir -p logs

NAMES=(KGW Unigram Unbiased DIP SynthID EXPEdit ITSEdit SEMSTAMP SIR)   # same order as in the sbatch scripts
ALL="0 4 8"                             # KGW, SynthID, SIR only, by decision (one per family; fewer jobs)
NO_SEMSTAMP="0 4 8"                     # B4, WS and SCTS skip SEMSTAMP (7): same as ALL while it is not in ALL
N_TEST=500                                   # N_WATERMARKED in common.py
X=out/external

lines() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }

todo() {    # todo <indices> <test, with $N = watermarker>: the indices whose test fails, i.e. not finished yet
    local out=() i
    for i in $1; do N=${NAMES[$i]}; eval "$2" || out+=("$i"); done
    echo "${out[*]}"
}

after() {   # after <job lists...>: the lists together
    echo "$*"
}

# One job per watermarker (an array of one task, so that the sbatch scripts read SLURM_ARRAY_TASK_ID), which waits
# only for the jobs of the same watermarker: a slow watermarker does not hold back the others.
submit() {  # submit <script> <indices> <gpus> <jobs to wait for> <script arguments...>: prints "index=jobid ..."
    local script=$1 indices=$2 gpus=$3 wait=$4 i w id; shift 4
    for i in $indices; do
        local dep=""
        for w in $wait; do [ "${w%%=*}" = "$i" ] && dep+=":${w#*=}"; done
        local name="${*:-ours}"                  # e.g. "B4 train" -> job name B4-train-KGW
        name="${name// /-}-${NAMES[$i]}"
        local cmd=(sbatch --parsable --array="$i" --gres=gpu:"$gpus" --cpus-per-task=8   # 8 CPUs for every job
                   --job-name="$name"
                   ${dep:+--dependency=afterok$dep} "$script" "$@")
        echo "${cmd[*]}" >&2
        if [ $SUBMIT = 1 ]; then id=$("${cmd[@]}"); else id=DRYRUN$RANDOM; fi
        echo -n "$i=$id "
    done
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
TEXTS_FEW=$(submit slurm/external.sbatch "$(todo "$ALL" '[ $(lines out/train/$N.jsonl) -ge 120 ]')" \
    1 "" train-texts 120)                                                      # RLCracker
TEXTS=$(submit slurm/external.sbatch "$(todo "$NO_SEMSTAMP" '[ $(lines out/train/$N.jsonl) -ge 100000 ]')" \
    1 "$TEXTS_FEW" train-texts 100000)                    # continues the same file: B4 (100,000), WS (first 30,000)

# 2. Our attack (slurm/job.sbatch: its generation and calibration steps find their outputs and skip)
submit slurm/job.sbatch "$(todo "$ALL" '[ -f out/summary/$N.csv ]')" 1 "$BASE" > /dev/null

# 3. External attacks without training
for attack in DIPPER-20 DIPPER-40 DIPPER-60 SIRA BIRA; do ext $attack "$ALL" 1 "$BASE" > /dev/null; done
ext TSAPA "$ALL" 1 "$BASE" > /dev/null
ext SCTS "$NO_SEMSTAMP" 1 "$BASE" > /dev/null
ext WS "$NO_SEMSTAMP" 1 "$(after "$BASE" "$TEXTS")" > /dev/null

# 4. External attacks with training: each stage waits for the previous one
TRAIN=$(submit slurm/external.sbatch "$(todo "$ALL" "$(trained RLCracker adapter_config.json)")" 1 "$TEXTS_FEW" \
    RLCracker train)
ext RLCracker "$ALL" 1 "$(after "$BASE" "$TRAIN")" > /dev/null

ADAPTIVE=$ALL
DATA=$(submit slurm/external.sbatch "$(todo "$ADAPTIVE" \
    "$(trained Adaptive adapter_config.json) || [ \$(ls $X/Adaptive/work/\$N/results/\${N}_edit*.tsv 2>/dev/null | wc -l) -eq 32 ]")" \
    2 "" Adaptive data)
TRAIN=$(submit slurm/external.sbatch "$(todo "$ADAPTIVE" "$(trained Adaptive adapter_config.json)")" 1 "$DATA" \
    Adaptive train)
ext Adaptive "$ADAPTIVE" 1 "$(after "$BASE" "$TRAIN")" > /dev/null

TRAIN=$(submit slurm/external.sbatch "$(todo "$NO_SEMSTAMP" \
    "[ -f $X/B4/work/\$N/gemma-2-2b-it-distilled/config.json ] || [ -f $X/B4/summary/\$N.csv ]")" 1 "$TEXTS" B4 train)
ext B4 "$NO_SEMSTAMP" 1 "$(after "$BASE" "$TRAIN")" > /dev/null

[ $SUBMIT = 1 ] && echo "submitted; check with: squeue --me" || echo "dry run: add --submit to submit these jobs"
