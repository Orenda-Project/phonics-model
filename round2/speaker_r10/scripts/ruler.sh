#!/bin/bash
# usage: ruler.sh ONNX TAG  -> synth (cpu) + v6 + aggregate line appended to logs/ruler.txt
S=~/kamal/phonics-model/round2/speaker_r10; cd $S; source ~/kamal/phonics-model/.venv-piper/bin/activate
nice -n 15 python scripts/ruler10.py synth $1 $2 2>&1 | tail -1; deactivate
D=$S/res/ruler/$2; cd ~/kamal/phonics-model/round2/speaker_r9/scripts && HF_HUB_OFFLINE=1 nice -n 15 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py $D/clips.jsonl $D/s6.jsonl 2>&1 | tail -1
python3 $S/scripts/ruler10.py agg $2 | tee -a $S/logs/ruler.txt
