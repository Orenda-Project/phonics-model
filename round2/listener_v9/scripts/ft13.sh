#!/bin/bash
# usage: ft13.sh NAME INIT LR STEPS SEED WRONGTP PHP [teacher=tf6]   short fine-tune of a 3mb student (train_tiny12.py, td6 data mix), then cand13.sh eval. ONE own job; needs MemAvailable >= 46 GB at launch.
N=$1; INIT=$2; LR=$3; STEPS=$4; SEED=$5; WTP=$6; PHP=$7; TEA=${8:-tf6}
V9=$HOME/kamal/phonics-model/round2/listener_v9; V7=${V9/listener_v9/listener_v7}; P=$HOME/kamal/sound-garden-listen/venv/bin/python
until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 46 ]; do sleep 60; done
cd $V7; export HF_HUB_OFFLINE=1 PCREP=8 PLMIX=0.10 CHILDMIX=0.06 MUHMIX=0.10 AVMIX=0.05 AVCMIX=0.15 PHPMIX=$PHP PHNMIX=0.04 PHCHILD=0.5 WRONGTP=$WTP
nice -n 10 $P -I $V9/scripts/${TRAIN:-train_tiny12.py} --teacher ../listener_v9/runs/$TEA/final.pt --enc xlsr --verifier ../listener_v9/runs/$TEA/verifier.pt --bs 96 --workers 3 --ckpt-every 250 --sizes 3mb --narrow 0.35 \
  --list all --data hil,r2,r3,chk,pcoll,ln7 --packs work/nnces,work/l2arctic,work/elit --steps $STEPS --name $N --lr $LR --seed $SEED --init $INIT > $V9/logs/train_$N.log 2>&1
cd $V9; [ -f runs/$N/3mb.pt ] && ./scripts/cand13.sh $N >> logs/cand13_$N.out 2>&1
