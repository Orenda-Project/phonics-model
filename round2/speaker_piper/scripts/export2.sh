#!/bin/bash
# export checkpoints of a run to ONNX. usage: export2.sh RUN [step numbers...]  (no steps = all)
R=$HOME/kamal/phonics-model; SP=$R/round2/speaker_piper; RUN=$1; shift; mkdir -p $SP/exports/$RUN $SP/logs
export TORCH_HOME=$R/round1/torch-home; cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate
if [ $# -eq 0 ]; then L=$(ls $SP/runs/$RUN/ckpts/step*.ckpt); else L=""; for s in "$@"; do L="$L $SP/runs/$RUN/ckpts/step$s.ckpt"; done; fi
for c in $L; do s=$(basename $c .ckpt); o=$SP/exports/$RUN/$s.onnx; [ -f $o ] && continue
  python3 -m piper_tts.train.export_onnx --checkpoint $c --output-file $o > $SP/logs/export_${RUN}_$s.log 2>&1 && echo ok $s || echo FAIL $s
  cp $SP/runs/$RUN/en_GB-r2$RUN.onnx.json $o.json; done
