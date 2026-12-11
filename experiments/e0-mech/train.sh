#!/bin/bash
# E0-mech fit: tiny run, 30 steps, batch 4. Run on spark from anywhere.
R=$HOME/kamal/phonics-model; D=$R/e0-mech
export TORCH_HOME=$D/torch-home   # keeps UTMOS hub cache inside e0-mech
cd $R/ext/piper1-gpl && source $R/.venv-piper/bin/activate
/usr/bin/time -v python3 -m piper_tts.train fit \
  --data.voice_name en_GB-e0mech \
  --data.dataset_type phoneme_ids \
  --data.num_symbols 256 \
  --data.phonemes_path $D/data/phonemes.json \
  --data.csv_path $D/data/metadata.csv \
  --data.audio_dir $D/data/wavs/ \
  --data.espeak_voice en-gb \
  --data.cache_dir $D/data/cache/ \
  --data.config_path $D/run/en_GB-e0mech-medium.onnx.json \
  --data.batch_size 4 \
  --data.trim_silence false \
  --model.sample_rate 22050 \
  --model.warmstart_ckpt "$R/ckpt/en/en_GB/alba/medium/epoch=999-step=376000.ckpt" \
  --trainer.max_steps 30 \
  --trainer.max_epochs 100 \
  --trainer.log_every_n_steps 1 \
  --trainer.default_root_dir $D/run
