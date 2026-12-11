#!/bin/bash
# round1 Piper fit. usage: train_run.sh NAME CSV AUDIO_DIR VAL_SPLIT [MAX_STEPS] [BATCH] [LR_G] [LR_D]
# Same command and workarounds as experiments/e0-mech/train.sh (dataset_type phoneme_ids, trim_silence false,
# TORCH_HOME with SpeechMOS pre-seeded). Differences: validation_split small, num_test_examples 3 (needed: val_mos is computed on them),
# constant LR (lr_decay 1.0), extra ModelCheckpoint every 250 trainer steps (keeps every one: save_top_k -1).
NAME=$1; CSV=$2; AUDIO=$3; VS=$4; STEPS=${5:-6000}; BS=${6:-8}; LRG=${7:-1e-4}; LRD=${8:-5e-5}
R=$HOME/kamal/phonics-model; D=$R/round1; RUN=$D/runs/$NAME
export TORCH_HOME=$D/torch-home   # copy of e0-mech/torch-home (UTMOS + SpeechMOS)
mkdir -p $RUN
cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate
python3 -m piper_tts.train fit \
  --data.voice_name en_GB-r1$NAME \
  --data.dataset_type phoneme_ids --data.num_symbols 256 \
  --data.phonemes_path $D/data/phonemes.json \
  --data.csv_path $CSV --data.audio_dir $AUDIO \
  --data.espeak_voice en-gb --data.cache_dir $RUN/cache/ \
  --data.config_path $RUN/en_GB-r1$NAME-medium.onnx.json \
  --data.batch_size $BS --data.trim_silence false \
  --data.validation_split $VS --data.num_test_examples 3 \
  --model.sample_rate 22050 \
  --model.warmstart_ckpt "$R/ckpt/en/en_GB/alba/medium/epoch=999-step=376000.ckpt" \
  --model.learning_rate $LRG --model.learning_rate_d $LRD --model.lr_decay 1.0 --model.lr_decay_d 1.0 \
  --trainer.max_steps $STEPS --trainer.max_epochs 100000 --trainer.log_every_n_steps 1 \
  --trainer.check_val_every_n_epoch 10 \
  --trainer.callbacks+=lightning.pytorch.callbacks.ModelCheckpoint \
  --trainer.callbacks.dirpath=$RUN/ckpts --trainer.callbacks.monitor=null \
  --trainer.callbacks.every_n_train_steps=250 --trainer.callbacks.save_top_k=-1 --trainer.callbacks.save_weights_only=true \
  --trainer.callbacks.filename='step{step}' --trainer.callbacks.auto_insert_metric_name=false \
  --trainer.default_root_dir $RUN
