#!/bin/bash
# usage: bake_best.sh TAG   (exports/TAG.onnx) -> res/bake/TAGfix_p228 (fixnoise -> bake -> phonrec -> pickclean), CPU, run under nice 10. Same steps as bakeX2.sh.
cd ~/kamal/phonics-model/round2/speaker_r10; TAG=$1; T=${TAG}fix_p228
[ -f exports/${TAG}_fixnoise.onnx ] || nice -n 10 ~/kamal/phonics-model/.venv-piper/bin/python scripts/fixnoise10.py exports/$TAG.onnx exports/${TAG}_fixnoise.onnx
cp --update=none exports/$TAG.onnx.json exports/${TAG}_fixnoise.onnx.json
bash scripts/bake.sh exports/${TAG}_fixnoise.onnx vctk_p228 $T
PAT="cons-m__* cons-n__* digraph-ng__* cons-l__* cons-r__* cons-f__* cons-s__* digraph-sh__* digraph-th-quiet__* cons-v__* cons-z__* digraph-zh__* digraph-th-voiced__* cons-y__* cons-w__* cons-h__* extra-qu__*" nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I scripts/phonrec10.py res/bake/$T > /dev/null 2>&1
python3 scripts/pickclean10.py res/bake/$T
echo BAKE_DONE
