#!/bin/bash
# eval snapshots one at a time: verifier on the frozen snapshot, then calibration on the held-out sets.  usage: eval_chain8.sh T1:6000 T2_3:2000 ...
cd $HOME/kamal/phonics-model/round2/listener_v8; export HF_HUB_OFFLINE=1 PCREP=8 LONGP=0.25; P=$HOME/kamal/sound-garden-listen/venv/bin/python
for a in "$@"; do n=${a%%:*}; st=${a##*:}; out=v8_${n}_${st}; ck=runs/$n/snap_$st.pt; [ -f $ck ] || cp runs/$n/final.pt $ck
  echo "$(date +%T) verify_start $out" >> logs/manual_eval.log
  nice -n 10 $P -I scripts/verify8.py c5_chk --ckpt $PWD/$ck --data hil,r2,r3,chk,pcoll,ln7 --out $out > logs/verify_$out.log 2>&1; rc=$?
  echo "$(date +%T) verify_end $out exit=$rc" >> logs/manual_eval.log; [ $rc = 0 ] || continue
  o=$(CUDA_VISIBLE_DEVICES= nice -n 10 $P -I ../listener_v7/scripts/calibrate7.py $out 2>&1 | grep -E "^(M|top1|ear M3)" | cut -c1-600)
  printf "\n## %s step %s (manual eval %s)  teacher=%s\n\`\`\`\n%s\n\`\`\`\n" $n $st "$(date +%H:%M)" $out "$o" >> logs/overnight_results.md
  cp ../listener_v7/preds/calib_$out.json ../listener_v7/preds/pairs_$out.npz preds/ 2>/dev/null; echo "$(date +%T) eval_done $out" >> logs/manual_eval.log
done; echo ALLDONE >> logs/manual_eval.log
