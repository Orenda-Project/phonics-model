#!/bin/bash
# usage: score6.sh clips.jsonl out.jsonl   (spark)
cd ~/kamal/phonics-model/round2/speaker_r6/scripts
HF_HUB_OFFLINE=1 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py "$@"
