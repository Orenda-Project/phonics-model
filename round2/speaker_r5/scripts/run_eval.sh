#!/bin/bash
# usage: run_eval.sh NAME   (spark)  -> res/m_NAME.jsonl (measures) and res/s_NAME.jsonl (frozen listener)
cd ~/kamal/phonics-model/round2/speaker_r5
TORCH_HOME=~/kamal/phonics-model/round2/speaker_r4/torchhub ../../.venv-a/bin/python -I scripts/eval_rows.py res/clips_$1.jsonl res/m_$1.jsonl 2>&1 | grep -v -i warn | tail -3
