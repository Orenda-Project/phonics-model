#!/bin/bash
# usage: score.sh clips.jsonl out.jsonl [--noreal]   (run on spark)  same listener / preprocessing as the cross-test
cd ~/kamal/phonics-model/round2/speaker_r4/scripts
HF_HUB_OFFLINE=1 HF_HOME=~/kamal/phonics-model/round2/listener_v4/hf_home ~/kamal/sound-garden-listen/venv/bin/python -I score_clips.py "$@"
