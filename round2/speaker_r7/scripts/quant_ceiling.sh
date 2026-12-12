#!/bin/bash
cd ~/kamal/phonics-model/round2/speaker_r7/scripts
~/kamal/phonics-model/.venv-a/bin/python -I ceiling.py hifigan_uni_fp16 hifigan_uni_q8 bigvgan_base_fp16 bigvgan_base_q8 bigvgan22_q8
args=""; for v in hifigan_uni_fp16 hifigan_uni_q8 bigvgan_base_fp16 bigvgan_base_q8 bigvgan22_q8; do args="$args cs_${v}_real_human cs_${v}_real_rc"; done
./score7.sh $args
echo QDONE
