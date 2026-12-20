#!/bin/bash
# usage: bake4_export.sh RUN STEP  -> res/bake4/exports/RUN_STEP_fixnoise.onnx(+.json)  (export_onnx + fixnoise10.py, same as snap10.sh)
RUN=$1; N=$2; R=$HOME/kamal/phonics-model; S=$R/round2/speaker_r10; cd $S; mkdir -p res/bake4/exports
export TORCH_HOME=$R/round1/torch-home; source $R/.venv-piper/bin/activate
( cd $R/ext/piper1-gpl && nice -n 10 python3 -m piper_tts.train.export_onnx --checkpoint $S/runs/$RUN/ckpts/step$N.ckpt --output-file $S/res/bake4/exports/${RUN}_$N.onnx > $S/logs/bk4exp_${RUN}_$N.log 2>&1 )
nice -n 10 python3 scripts/fixnoise10.py res/bake4/exports/${RUN}_$N.onnx res/bake4/exports/${RUN}_${N}_fixnoise.onnx >> logs/bk4exp_${RUN}_$N.log 2>&1
cp runs/$RUN/en_GB-bk4$RUN.onnx.json res/bake4/exports/${RUN}_${N}_fixnoise.onnx.json; rm -f res/bake4/exports/${RUN}_$N.onnx res/bake4/exports/${RUN}_$N.onnx.json; ls -la res/bake4/exports | grep ${RUN}_$N
