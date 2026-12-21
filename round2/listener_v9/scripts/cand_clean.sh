#!/bin/bash
# usage: cand_clean.sh NAME [RUNDIR]   CPU only, nice 10. Student in runs/NAME/3mb.pt (or RUNDIR/3mb.pt, e.g. a checkpoint copy) -> export -> score T2 + clean dev -> analyze_clean (thresholds from the clean dev pool only) -> g3 (gb_g3) with those thresholds.
N=$1; V9=$HOME/kamal/phonics-model/round2/listener_v9; V7=${V9/listener_v9/listener_v7}; P=$HOME/kamal/sound-garden-listen/venv/bin/python; cd $V9; RD=${2:-runs/$N}
AV=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); [ "$AV" -lt 42 ] && { echo "avail $AV GB < 42"; exit 3; }
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1; mkdir -p export/$N
nice -n 10 $P -I $V7/scripts/export_tiny7.py $RD export/$N > logs/export_$N.log 2>&1 || { echo export failed; exit 1; }
nice -n 10 $P -I scripts/score_t2.py $N onnx export/$N/listener_v7_tiny_3mb.onnx t2 cdev > logs/t2_score_$N.log 2>&1 || { echo score failed; exit 1; }
nice -n 10 $P -I scripts/analyze_clean.py $N > logs/analyze_clean_$N.log 2>&1 || { echo analyze failed; exit 1; }
awk -F'\t' -v m="${N}_cd" '$3!=m' g3/GB_SCORES.tsv > g3/GB_SCORES.tsv.tmp && mv g3/GB_SCORES.tsv.tmp g3/GB_SCORES.tsv
nice -n 10 $P -I scripts/gb_g3.py ${N}_cd=export/$N/listener_v7_tiny_3mb.onnx > logs/gb_g3_${N}_cd.log 2>&1
cat logs/analyze_clean_$N.log; nice -n 10 $P -I scripts/gb_g3_an.py 2>/dev/null | grep -E "^(${N}_cd|td5b|td5b_cd|X1) "
echo "DONE $N" >> logs/cand_clean.log
