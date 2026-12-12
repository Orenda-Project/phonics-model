#!/bin/bash
# usage: qrun.sh clips.jsonl out.jsonl   (spark)
cd ~/kamal/phonics-model/round2/speaker_r4
TORCH_HOME=$PWD/torchhub ../../.venv-a/bin/python scripts/quality.py "$1" "$2" 2>&1 | grep -v Warning | tail -3
