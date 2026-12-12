#!/bin/bash
# usage: [EXTRA="--gate -8.5"] run_tiny_eval.sh <acoustic ck name e.g. r9> <vocoder ck e.g. vocH4> <tag> [lens ...]   (spark)
# export (export4.py) -> synth 47 sounds x 4 voices -> listener scores (same script as the cross-test) -> quality numbers
cd ~/kamal/phonics-model/round2/speaker_tiny
AC=$1; VOC=$2; TAG=$3; shift 3; LENS=${@:-natural stop045}
mkdir -p export/$TAG
[ -f export/$TAG/tiny_speaker_fp16.onnx ] || ../../.venv-a/bin/python export4.py --ac ck/ac_$AC.pt --voc ck/$VOC.pt --out export/$TAG $EXTRA > ../speaker_r4/logs/export_$TAG.log 2>&1
for L in $LENS; do
  ../../.venv-a/bin/python ../speaker_r4/scripts/synth_tiny.py --onnx export/$TAG/tiny_speaker_fp16.onnx --tag $TAG --lens $L > /dev/null
  ../speaker_r4/scripts/score.sh $PWD/../speaker_r4/clips_${TAG}_$L.jsonl $PWD/../speaker_r4/scores_${TAG}_$L.jsonl --noreal > /dev/null 2>&1
  ../speaker_r4/scripts/qrun.sh $PWD/../speaker_r4/clips_${TAG}_$L.jsonl $PWD/../speaker_r4/quality_${TAG}_$L.jsonl > /dev/null 2>&1
done
echo done $TAG
