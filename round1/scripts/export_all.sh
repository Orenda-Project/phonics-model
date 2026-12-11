#!/bin/bash
# export every checkpoint of a run to ONNX (+ the config json beside it). usage: export_all.sh NAME
R=$HOME/kamal/phonics-model; D=$R/round1; NAME=$1; mkdir -p $D/exports/$NAME
export TORCH_HOME=$D/torch-home; cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate
for c in $D/runs/$NAME/ckpts/step*.ckpt; do
  s=$(basename $c .ckpt); o=$D/exports/$NAME/$s.onnx
  [ -f $o ] && continue
  python3 -m piper_tts.train.export_onnx --checkpoint $c --output-file $o > $D/logs/export_${NAME}_$s.log 2>&1 && echo ok $s || echo FAIL $s
  cp $D/runs/$NAME/en_GB-r1$NAME-medium.onnx.json $o.json
done
