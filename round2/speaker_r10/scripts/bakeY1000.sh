#!/bin/bash
# 12-17: bake Y_1000 (fixed-noise) for p228, then phone-critic pick (pickclean10), same as bakeX2.sh.
cd ~/kamal/phonics-model/round2/speaker_r10; T=Y_1000fix_p228
[ -f exports/Y_1000_fixnoise.onnx ] || nice -n 15 ~/kamal/phonics-model/.venv-piper/bin/python scripts/fixnoise10.py exports/Y_1000.onnx exports/Y_1000_fixnoise.onnx
cp -n exports/Y_1000.onnx.json exports/Y_1000_fixnoise.onnx.json
bash scripts/bake.sh exports/Y_1000_fixnoise.onnx vctk_p228 $T
PAT="cons-m__* cons-n__* digraph-ng__* cons-l__* cons-r__* cons-f__* cons-s__* digraph-sh__* digraph-th-quiet__* cons-v__* cons-z__* digraph-zh__* digraph-th-voiced__* cons-y__* cons-w__* cons-h__* extra-qu__*" nice -n 15 ~/kamal/sound-garden-listen/venv/bin/python -I scripts/phonrec10.py res/bake/$T > /dev/null 2>&1
python3 scripts/pickclean10.py res/bake/$T
echo BAKEY1000_DONE
