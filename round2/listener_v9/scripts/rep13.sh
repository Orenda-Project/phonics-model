#!/bin/bash
# usage: rep13.sh NAME... : T2 oracle, g3 ship-threshold CLEAN/consonant/near-wrong, equal-CLEAN near-wrong, natural real-muh
cd $HOME/kamal/phonics-model/round2/listener_v9; P=$HOME/kamal/sound-garden-listen/venv/bin/python
$P -I scripts/gb_roc.py > /tmp/roc13.txt 2>&1; $P -I scripts/gb_g3_an.py > /tmp/an13.txt 2>&1
for N in "$@"; do
  echo "== $N | T2 oracle $(grep "== $N | base |" logs/t2_analyze_$N.log | head -1 | sed 's/.*oracle accept at T2 WA 10%: //')"
  grep "^$N " /tmp/an13.txt
  grep -o "$N CLEAN [0-9.]*@nw[0-9.]*" /tmp/roc13.txt | tr '\n' ';'; grep "^$N CLEAN" /tmp/roc13.txt
  grep -E "^\| $N \|" logs/natural_$N.log | head -2 | cut -c1-200
done
