#!/bin/bash
# re-run only the steps after export for NAME (for a failed eval)
N=$1; V9=$HOME/kamal/phonics-model/round2/listener_v9; V7=${V9/listener_v9/listener_v7}; P=$HOME/kamal/sound-garden-listen/venv/bin/python; cd $V9
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
nice -n 10 bash $V7/scripts/eval_model7.sh ${N}_3mb $V9/export/$N/listener_v7_tiny_3mb.onnx >> logs/eval_${N}_3mb.log 2>&1
nice -n 10 $P -I scripts/gb_g3.py $N=export/$N/listener_v7_tiny_3mb.onnx > logs/gb_g3_$N.log 2>&1
nice -n 10 $P -I scripts/natural_av_check.py teacher_v6 teacher_tf5 X1 td5b $N >> logs/natural_$N.log 2>&1
echo "DONE2 $N" >> logs/cand13.log
