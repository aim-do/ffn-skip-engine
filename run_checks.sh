#!/bin/bash
# Calibration, speed and loss runs of the engine on Minitron-4B-Base Q4_K_M, with the arguments of the recorded run.
# usage: run_checks.sh ENGINE_BINARY MODEL.gguf EVAL_TOKENS.bin CAL_TOKENS.bin OUT_DIR [THREADS]
# OUT_DIR must be new or empty.
# One run at a time; the loss runs take 16,384 decoding steps each.
set -e
E=$1; G=$2; EV=$3; CAL=$4; O=$5; T=${6:-4}
ARCH="--layers 32 --d 3072 --ff 9216 --heads 24 --kv 8 --hd 128 --rot 64 --vocab 256000 --eps 1e-05 --theta 10000"
export OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=true OMP_PLACES=cores
if [ -n "$(ls -A "$O" 2>/dev/null)" ]; then echo "$O is not empty; give a new folder so that earlier results are not overwritten" >&2; exit 1; fi
mkdir -p "$O"
BASE="$E --gguf $G --tokens $EV --cal-tokens $CAL $ARCH --threads $T --pf 4"

# 1. Thresholds of the early termination: for every hidden unit, the RMS error of its coarse estimate on 2,048 calibration tokens.
$BASE --task bench --mode skipdown --head dense --abort 0.5 --abort-cal-tokens "$CAL" --abort-cal-n 2048 --abort-save "$O/abort_cal.bin" --n-prompt 8 --n-gen 4 > "$O/cal_abort.txt"
# 2. Scale and offset of the 2-bit sketch of the output layer.
$BASE --task bench --mode skipdown --head two2 --cand-frac 0.02 --cal-n 64 --n-prompt 8 --n-gen 4 > "$O/cal_head.txt"
read HC HB < <(sed -n 's/.*ENGINE head selfcheck=ok bpw=[0-9]* c=\([-0-9.eE]*\) b=\([-0-9.eE]*\).*/\1 \2/p' "$O/cal_head.txt")
echo "head calibration: c=$HC b=$HB"

DENSE="--mode dense --head dense"
SKIP="--mode skipdown --head two2 --cand-frac 0.02 --head-c $HC --head-b $HB"
FULL="$SKIP --abort 0.5 --abort-load $O/abort_cal.bin"

# 3. Speed: 64 prompt tokens, 64 generated, three alternating rounds.
: > "$O/bench.txt"
for round in 1 2 3; do
    for name in DENSE SKIP FULL; do
        $BASE --task bench --n-prompt 64 --n-gen 64 ${!name} | grep ENGINE_BENCH | sed "s/^/round $round $name /" >> "$O/bench.txt"
    done
done
# 4. Loss on the evaluation set: 64 sequences, 16,384 predictions.
for name in DENSE SKIP FULL; do
    $BASE --task check ${!name} | grep --line-buffered -E "ENGINE_SEQ|ENGINE_CHECK" > "$O/check_$name.txt"
done
echo "done $(date -u +%H:%M:%S)"
