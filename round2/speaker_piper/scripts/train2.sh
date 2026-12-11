#!/bin/bash
# round2 Piper fit. usage: train2.sh RUNNAME DATADIR(name under speaker_piper/data) BASE_CKPT SR STEPS BATCH LR_G LR_D [extra flags...]
# Same workarounds as round 1 / e0-mech. Saves a weights-only checkpoint every 250 trainer steps.
RUN=$1; DATA=$2; BASE=$3; SR=$4; STEPS=$5; BS=$6; LRG=$7; LRD=$8; shift 8
R=$HOME/kamal/phonics-model; SP=$R/round2/speaker_piper; RD=$SP/runs/$RUN; mkdir -p $RD
export TORCH_HOME=$R/round1/torch-home
cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate
python3 -m piper_tts.train fit \
  --data.voice_name en_GB-r2$RUN \
  --data.dataset_type phoneme_ids --data.num_symbols 256 \
  --data.phonemes_path $R/round1/data/phonemes.json \
  --data.csv_path $SP/data/$DATA/metadata.csv --data.audio_dir $SP/data/$DATA/wavs/ \
  --data.espeak_voice en-gb --data.cache_dir $RD/cache/ \
  --data.config_path $RD/en_GB-r2$RUN.onnx.json \
  --data.batch_size $BS --data.num_workers 4 --data.trim_silence false \
  --data.validation_split 0.05 --data.num_test_examples 3 \
  --model.sample_rate $SR \
  --model.warmstart_ckpt "$BASE" \
  --model.learning_rate $LRG --model.learning_rate_d $LRD --model.lr_decay 1.0 --model.lr_decay_d 1.0 \
  --trainer.max_steps $STEPS --trainer.max_epochs 100000 --trainer.log_every_n_steps 1 \
  --trainer.check_val_every_n_epoch 10 \
  --trainer.callbacks+=lightning.pytorch.callbacks.ModelCheckpoint \
  --trainer.callbacks.dirpath=$RD/ckpts --trainer.callbacks.monitor=null \
  --trainer.callbacks.every_n_train_steps=250 --trainer.callbacks.save_top_k=-1 --trainer.callbacks.save_weights_only=true \
  --trainer.callbacks.filename='step{step}' --trainer.callbacks.auto_insert_metric_name=false \
  --trainer.default_root_dir $RD "$@"
