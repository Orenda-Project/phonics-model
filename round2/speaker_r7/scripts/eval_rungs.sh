#!/bin/bash
# usage: eval_rungs.sh NAME [NAME...]    (spark) for each ck/NAME.pt: copy-synthesis (fp16-rounded and int8-simulated weights) of the real clips, then behind ac_v5a (public-safe, alice/seedvc)
# and behind r6 candidate 7c (ac_r6realsharp, rd_r001/none, INTERNAL ONLY), with and without the r6 fixed-seed pitch jitter (20 cents); all scored by listener v6 + measures.
cd ~/kamal/phonics-model/round2/speaker_r7/scripts; P=~/kamal/phonics-model/.venv-a/bin/python
AC5=../../speaker_tiny/ck/ac_v5a.pt; AC7C=../../speaker_r6/ck/ac_r6realsharp.pt
for n in "$@"; do
  $P -I cs_student.py ${n}h ../ck/$n.pt --half 2>&1 | tail -1
  $P -I cs_student.py ${n}q ../ck/$n.pt --q8 2>&1 | tail -1
  $P -I synth7.py a5_$n --ac $AC5 --voc $n --half --mel 2>&1 | tail -1
  $P -I synth7.py a5_${n}_j20 --ac $AC5 --voc $n --half --f0res 20 2>&1 | tail -1
  $P -I synth7.py a7c_$n --ac $AC7C --voc $n --half --voice rd_r001 --method none 2>&1 | tail -1
  $P -I synth7.py a7c_${n}_j20 --ac $AC7C --voc $n --half --voice rd_r001 --method none --f0res 20 2>&1 | tail -1
  ./score7.sh cs_${n}h_real_human cs_${n}h_real_rc cs_${n}q_real_human cs_${n}q_real_rc a5_$n a5_${n}_j20 a7c_$n a7c_${n}_j20
  echo EVALDONE $n
done
