#!/bin/bash
# round 10 Piper/VITS fit (multi-speaker, flag tokens 250 alone / 251 word). usage: train10.sh RUN METADATA_CSV BASE_CKPT_OR_NONE STEPS BATCH LR_G LR_D [extra flags]
# Run only under: nice -n 10, setsid nohup, status in logs/. Checkpoint (weights only) every 500 steps; resume: add --ckpt_path <runs/RUN/ckpts/stepN.ckpt> and drop warmstart.
RUN=$1; [ "$1" = "T" ] && export PRIOR_ONLY=1; [ "$1" = "U" ] && export DEC_ONLY=1; CSV=$2; BASE=$3; STEPS=$4; BS=$5; LRG=$6; LRD=$7; shift 7
R=$HOME/kamal/phonics-model; S=$R/round2/speaker_r10; RD=$S/runs/$RUN; mkdir -p $RD
export TORCH_HOME=$R/round1/torch-home
WS=(); [ "$BASE" != "NONE" ] && WS=(--model.warmstart_ckpt "$BASE")
cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate
exec python3 -m piper_tts.train fit \
  --data.voice_name en_GB-bk4$RUN --data.dataset_type phoneme_ids --data.num_symbols 256 --model.num_speakers 150 \
  --data.phonemes_path $R/round1/data/phonemes.json \
  --data.csv_path $CSV --data.audio_dir $S/data/mix/wavs/ \
  --data.espeak_voice en-gb --data.cache_dir $RD/cache/ --data.config_path $RD/en_GB-bk4$RUN.onnx.json \
  --data.batch_size $BS --data.num_workers 8 --data.trim_silence false --data.validation_split 0.01 --data.num_test_examples 3 \
  --model.sample_rate 22050 "${WS[@]}" \
  --model.learning_rate $LRG --model.learning_rate_d $LRD --model.lr_decay 1.0 --model.lr_decay_d 1.0 \
  --trainer.max_steps $STEPS --trainer.max_epochs 100000 --trainer.log_every_n_steps 50 --trainer.check_val_every_n_epoch 1000 \
  --trainer.callbacks+=lightning.pytorch.callbacks.ModelCheckpoint \
  --trainer.callbacks.dirpath=$RD/ckpts --trainer.callbacks.monitor=null \
  --trainer.callbacks.every_n_train_steps=500 --trainer.callbacks.save_top_k=-1 --trainer.callbacks.save_weights_only=false \
  --trainer.callbacks.filename='step{step}' --trainer.callbacks.auto_insert_metric_name=false \
  --trainer.default_root_dir $RD "$@"
