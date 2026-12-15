#!/bin/bash
# runs critic10 on every new iso_v03 snapshot (after its s6.jsonl exists), appends summary to logs/critic_log.txt
cd ~/kamal/phonics-model/round2/speaker_r10
while true; do
  for d in res/[A-Z]*[0-9]_iso_v03; do
    t=$(basename $d _iso_v03)
    [ -f $d/s6.jsonl ] && [ ! -f res/critic_$t.tsv ] || continue
    out=$(bash scripts/crit.sh $d $t 2>&1)
    v=$(echo "$out" | grep "recal 0.380" | sed 's/.*all \([0-9]*\)\/47.*wrong-18 \([0-9]*\)\/18.*/\1 w18=\2/')
    echo "$(date +%H:%M) $t v6recal=$v | $(echo "$out" | grep BIGGEST) | $(echo "$out" | grep MOS | sed 's/MOS model mean //')" >> logs/critic_log.txt
  done
  [ $(date +%s) -gt 1797400800 ] && exit
  sleep 120
done
