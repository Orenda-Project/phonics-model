#!/bin/bash
# Smoke test of the new speaker families (spark, nice 10, MINI csv of 600 rows sampled from the real Ys / Yw so the memory peak is ~5 GB): tiny run of each family's exact config (csv, base, lr, seed flag), 8 steps, ckpt every 4, ONNX export, 1-draw vowel test (gate path).
# Run names contain a hyphen so the queue's running() regex (en_GB-r10(\w+) ) never adopts or kills them. Deleted afterwards by the caller.
S=~/kamal/phonics-model/round2/speaker_r10; R=~/kamal/phonics-model; cd $S
python3 - <<'PY'
import random
random.seed(0); D = "data/mix"
for n in ("Ys", "Yw"):
    rows = open(f"{D}/metadata_{n}.csv").readlines(); fl = lambda l, k: f" {k} " in l.split("|")[2]
    pick = random.sample([l for l in rows if fl(l, 250)], 350) + random.sample([l for l in rows if fl(l, 251)], 120) + random.sample([l for l in rows if fl(l, 249)], 60) + ([l for l in rows if l.startswith("w1_")][:80] if n == "Yw" else [])
    open(f"{D}/metadata_smoke{n}.csv", "w").writelines(pick)
PY
BEST=$(cat res/BEST_SPEAKER.txt); BR=${BEST%_*}; BN=${BEST##*_}; BASEBEST=runs/$BR/ckpts/step$BN.ckpt
ALBA=../../ckpt/en/en_GB/alba/medium/epoch=999-step=376000.ckpt; X2=runs/X2/ckpts/step8000.ckpt
for cfg in "smoke-ys metadata_smokeYs.csv $BASEBEST 5e-6 11" "smoke-yw metadata_smokeYw.csv $BASEBEST 2e-6 12" "smoke-yf1 metadata_smokeYs.csv $ALBA 5e-5 13" "smoke-yf2 metadata_smokeYs.csv $X2 2e-5 14"; do
  set -- $cfg; RUN=$1; CSV=$2; BASE=$3; LR=$4; SEED=$5
  while [ $(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo) -lt 50 ]; do echo "$(date +%T) waiting for memory"; sleep 60; done
  echo "$(date +%T) START $RUN csv=$CSV base=$BASE lr=$LR seed=$SEED"
  nice -n 10 bash scripts/train10.sh $RUN $S/data/mix/$CSV $S/$BASE 8 32 $LR $LR --data.num_workers 3 --trainer.callbacks.every_n_train_steps=4 --seed_everything $SEED >> logs/train_$RUN.log 2>&1
  echo "$(date +%T) train rc=$? ckpts: $(ls runs/$RUN/ckpts 2>/dev/null | tr '\n' ' ')"
  [ -f runs/$RUN/ckpts/step8.ckpt ] || { echo "FAIL $RUN no step8 ckpt"; tail -5 logs/train_$RUN.log | cut -c1-300; continue; }
  ( cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate && nice -n 10 python3 -m piper_tts.train.export_onnx --checkpoint $S/runs/$RUN/ckpts/step8.ckpt --output-file $S/exports/${RUN}_8.onnx > $S/logs/exp_${RUN}_8.log 2>&1 )
  cp runs/$RUN/en_GB-r10$RUN.onnx.json exports/${RUN}_8.onnx.json; ls -la exports/${RUN}_8.onnx | awk '{print "export", $5, $9}'
  DRAWS=1 bash scripts/vowtest10.sh ${RUN}_8 2>&1 | tail -1
  rm -rf runs/$RUN/cache; echo "$(date +%T) DONE $RUN"
done
