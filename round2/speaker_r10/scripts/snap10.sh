#!/bin/bash
# watcher: for every new runs/RUN/ckpts/stepN.ckpt with N multiple of 1000 -> export ONNX, eval10 for two speakers, v6 score, whisper words. Appends to logs/snap_RUN.tsv. usage: snap10.sh RUN [stop_after_step]
RUN=$1; STOP=${2:-8000}; R=$HOME/kamal/phonics-model; S=$R/round2/speaker_r10; cd $S
export TORCH_HOME=$R/round1/torch-home; source $R/.venv-piper/bin/activate
while true; do
  for c in $(ls runs/$RUN/ckpts/step*.ckpt 2>/dev/null | sort -V); do
    n=$(basename $c .ckpt | sed s/step//); [ $((n % ${SNAP_EVERY:-250})) -ne 0 ] && continue
    [ -f exports/${RUN}_$n.done ] && continue
    ( cd $R/ext/piper1-gpl && nice -n 10 python3 -m piper_tts.train.export_onnx --checkpoint $S/$c --output-file $S/exports/${RUN}_$n.onnx > $S/logs/exp_${RUN}_$n.log 2>&1 )
    cp runs/$RUN/en_GB-r10$RUN.onnx.json exports/${RUN}_$n.onnx.json
    for sp in vctk_p225 iso_v03; do
      nice -n 10 python scripts/eval10.py exports/${RUN}_$n.onnx res/${RUN}${n}_$sp $sp > /dev/null 2>&1
      L=$(bash scripts/score10.sh res/${RUN}${n}_$sp 2>&1 | tr "\n" " ")
      W=$($R/.venv-a/bin/python scripts/words10.py res/${RUN}${n}_$sp 2>&1 | tail -1)
      printf "%s\t%s\t%s\t%s\t%s\n" "$(date +%H:%M)" "$RUN$n" "$sp" "$L" "$W" >> logs/snap_$RUN.tsv
    done
    touch exports/${RUN}_$n.done
  done
  [ -f runs/$RUN/ckpts/step$STOP.ckpt ] && [ -f exports/${RUN}_$STOP.done ] && break
  sleep 60
done
