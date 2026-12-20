#!/bin/bash
# usage: cand13.sh NAME   (3mb.pt already in runs/NAME). CPU only, nice 10. export -> T1c eval/calib -> T2 score+analyze -> gb_g3 -> natural_av_check. Aborts (exit 3) if MemAvailable < 46 GB.
N=$1; V9=$HOME/kamal/phonics-model/round2/listener_v9; V7=${V9/listener_v9/listener_v7}; P=$HOME/kamal/sound-garden-listen/venv/bin/python; cd $V9
AV=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); [ "$AV" -lt 46 ] && { echo "avail $AV GB < 46"; exit 3; }
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1; mkdir -p export/$N
nice -n 10 $P -I $V7/scripts/export_tiny7.py runs/$N export/$N > logs/export_$N.log 2>&1
nice -n 10 bash $V7/scripts/eval_model7.sh ${N}_3mb $V9/export/$N/listener_v7_tiny_3mb.onnx >> logs/eval_${N}_3mb.log 2>&1
nice -n 10 $P -I scripts/score_t2.py $N onnx export/$N/listener_v7_tiny_3mb.onnx t2 p7 cal > logs/t2_score_$N.log 2>&1
nice -n 10 $P -I scripts/analyze_t2.py X1 F v10a teacher_v6 $N > logs/t2_analyze_$N.log 2>&1
nice -n 10 $P -I scripts/gb_g3.py $N=export/$N/listener_v7_tiny_3mb.onnx > logs/gb_g3_$N.log 2>&1
nice -n 10 $P -I scripts/natural_av_check.py teacher_v6 teacher_tf5 X1 td5b $N >> logs/natural_$N.log 2>&1
echo "DONE $N" >> logs/cand13.log
