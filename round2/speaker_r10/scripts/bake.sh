#!/bin/bash
# usage: bake.sh ONNX VOICE TAG -> per-sound search, pick by v6, validate with tiny v7 listener + critic10 (UTMOS, faults)
cd ~/kamal/phonics-model/round2/speaker_r10; ONX=$1; V=$2; TAG=$3; D=res/bake/$TAG
source ~/kamal/phonics-model/.venv-piper/bin/activate; nice -n 15 python scripts/bake10.py synth $ONX $V $TAG | tail -1; deactivate
(cd ~/kamal/phonics-model/round2/speaker_r9/scripts && HF_HUB_OFFLINE=1 nice -n 15 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py ~/kamal/phonics-model/round2/speaker_r10/$D/clips.jsonl ~/kamal/phonics-model/round2/speaker_r10/$D/s6.jsonl 2>&1 | tail -1)
python3 scripts/bake10.py pick $TAG
PY=~/kamal/phonics-model/.venv-a/bin/python
nice -n 15 $PY scripts/check2.py $D/best 2>&1 | tail -1
bash scripts/score10.sh $D/best >/dev/null 2>&1; nice -n 15 $PY scripts/critic10.py $D/best res/crit/r9_ref bake_$TAG 2>/dev/null | grep -E "CRITIC|BIGGEST|MOS|  "
