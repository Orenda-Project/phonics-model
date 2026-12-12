#!/bin/bash
# usage: eval_model7.sh NAME FILE.onnx   (CPU only) -> preds/pairs_NAME.npz, preds/calib_NAME.json, preds/NAME.pc.metrics.json (v6 protocol on the v6 eval pack)
cd $HOME/kamal/phonics-model/round2/listener_v7; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=; P=$HOME/kamal/sound-garden-listen/venv/bin/python
$P -I scripts/score_pairs7.py $1 onnx $2 2>&1 | grep saved
$P -I scripts/calibrate7.py $1 2>&1 | grep -E "^(M|top1|ear)" | cut -c1-500
$P -I scripts/predict7.py $1 onnx $2 > logs/pred_$1.log 2>&1; $P -I scripts/metrics7.py $1 pc 2>&1 | tail -1 | cut -c1-600
