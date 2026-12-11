# E0-mech: does Piper train when every item is one isolated phoneme?

Date 2026-12-11 (checklist 0.3d). Plain facts. Nobody listened to anything; this test says nothing about sound quality.

## Answer

**One-token items train mechanically: yes.** A fit warm-started from the alba-medium base checkpoint ran 30 optimizer steps (2 epochs, validation on) on 47 items shaped `1 0 <id> 0 2` (and `1 0 <a> 0 <b> 0 2` for the two-symbol sounds) with no MAS error, no length error and no NaN. It wrote checkpoints, exported to ONNX, and the ONNX synthesizes single phonemes. **Attempts needed: 3** (attempts 1 and 2 failed on our command and environment, not on the data).

## Stand-in data (important)

The audio is the 47 untuned Piper probe clips `probe/piper-untuned/*_ls1.5.wav` on spark. They are **synthetic output of the base voice, used only to test the mechanics. They are not training data for anything.** Resampled to 22050 Hz mono 16-bit (they already were 22050). Ids are the ones the probe fed (from the checkpoint's `phoneme_id_map`, first id of each symbol). CSV columns `file|text|ids`, delimiter `|`, `^ _ ... $` written by us. 47 rows; 39 distinct symbols used; Piper split 10% off for validation (4 items), leaving 43 train items = 9 batches of 4 (last batch short).

## Versions

piper1-gpl commit eb3006d (piper-tts 1.9.0 editable), torch 2.15.0+cu132, lightning 2.6.6, onnx 1.23.2, onnxruntime 1.32.0, Python 3.12.16 (`.venv-piper`). Added to `.venv-piper` during this test: `torchaudio==2.11.1` (`--no-deps`, same as `.venv-a`).

## Commands

Scripts saved here: `prep_data.py` (build dataset), `train.sh` (fit), `read_loss.py` (read TensorBoard scalars), `synth.py` (synthesize and compare). Final fit command (in `train.sh`, `TORCH_HOME` set to a folder inside e0-mech):

```
python3 -m piper_tts.train fit \
  --data.voice_name en_GB-e0mech --data.dataset_type phoneme_ids --data.num_symbols 256 \
  --data.phonemes_path e0-mech/data/phonemes.json --data.csv_path e0-mech/data/metadata.csv \
  --data.audio_dir e0-mech/data/wavs/ --data.espeak_voice en-gb --data.cache_dir e0-mech/data/cache/ \
  --data.config_path e0-mech/run/en_GB-e0mech-medium.onnx.json --data.batch_size 4 --data.trim_silence false \
  --model.sample_rate 22050 --model.warmstart_ckpt .../alba/medium/epoch=999-step=376000.ckpt \
  --trainer.max_steps 30 --trainer.max_epochs 100 --trainer.log_every_n_steps 1 \
  --trainer.default_root_dir e0-mech/run
python3 -m piper_tts.train.export_onnx --checkpoint .../version_0/checkpoints/last.ckpt --output-file e0-mech/export/en_GB-e0mech-medium.onnx
```

## What happened, attempt by attempt

1. **Failed in 2 s:** `error: unrecognized arguments: --data.data_type phoneme_ids`. At this commit the flag is `--data.dataset_type` (enum `text` or `phoneme_ids`).
2. **Failed after ~23 s, after training and validation had run:** `MisconfigurationException: ModelCheckpoint(monitor='val_mos') could not find the monitored key`. Cause: Piper loads the UTMOS scorer with `torch.hub.load("tarepan/SpeechMOS:v1.2.0", ...)`. On spark that crashed inside torch (`torch/hub.py` `_validate_not_a_forked_repo`: `KeyError: 'Authorization'`; a GitHub API check). Piper caught it, disabled `val_mos`, but its default `ModelCheckpoint(monitor="val_mos")` in `__main__.py` then raises with Lightning 2.6.6 (the code comment says it "simply finds nothing to save"; with this Lightning it raises). Setting `--model.mos_metric none` would not help, because the callback is still created.
3. **Fix in our inputs, no Piper source patch:** put the SpeechMOS v1.2.0 source zip (from codeload.github.com) into `$TORCH_HOME/hub/tarepan_SpeechMOS_v1.2.0` so torch finds it in cache and skips the GitHub check, `pip install --no-deps torchaudio==2.11.1` into `.venv-piper` (UTMOS imports it), and let it download the 392 MB UTMOS weights (`utmos22_strong_step7459_v1.pt`). Result: ran to `max_steps=30`, exit status 0, `val_mos=1.93`.

## Numbers

- Wall time, attempt 3: 24.8 s total for the whole process (includes start-up, dataset prep, warm start, 2 epochs, 2 validations with UTMOS). Training speed in the log: about 4.8 it/s at batch 4 (CPU/GPU mix; the log also shows `num_workers=1` is a bottleneck warning). Peak process RAM 4.98 GB.
- GPU memory: 2.9 GB (nvidia-smi per-process, sampled while running: 2894 and 2926 MiB). The GPU was lightly used by others (about 0.5 GB, 4% util); free RAM 69 GB at start. Note GB10 reports unified memory, so total GPU memory shows N/A.
- Losses (TensorBoard, logged every batch; each Lightning `step` counts both optimizers, so 30 trainer steps = 15 logged batches): `loss_g` first 35.58 (batch 0), last 32.09 (batch 14), min 23.31. `loss_d` 3.28 then 2.95. `train_mel` 0.584 then 0.520 (min 0.299). `train_dur` 3.28 then 2.45. `train_kl` 2.49 then 2.79. Validation (once, step 8): `val_mel` 0.3435, `val_dur` 2.545, `val_loss` 25.26, `val_mos` 1.93. Individual batch losses are noisy; 15 batches say nothing about learning, only that the numbers are finite and the loop runs.
- Warm start log line: "Copied 784 parameters (54 skipped; new modules such as the MRD start fresh)".
- Trainer warning: "Only ~81 vocoder passes" (because of 100 max_epochs and 43 tiny clips; expected here).
- Checkpoints: `last.ckpt` plus top-5 style files (each about 850 MB). ONNX export worked: 63,516,051 bytes (base voice is 63,221,984). ONNX inputs: `input` int64 [batch, phonemes], `input_lengths` int64 [batch], `scales` float32 [3]; no `sid`. The export wrote no `.onnx.json`; the training JSON `run/en_GB-e0mech-medium.onnx.json` is the beside-file (copied to `export/`).

## Synthesis (ids `1 0 <id> 0 2`, noise_scale 0.667, noise_w 0.8, seed 0, CPU onnxruntime)

Duration s / peak (0 to 1). "after" = 30-step model, "untuned" = base voice, same ids, same scales. Nobody judged correctness. Note the untuned numbers here differ slightly from the probe report (noise draws differ by run).

| sound | id | ls 1.0 after | ls 1.0 untuned | ls 1.5 after | ls 1.5 untuned |
|---|---|---|---|---|---|
| s | 31 | 0.464 / 0.043 | 0.232 / 0.032 | 0.546 / 0.053 | 0.348 / 0.028 |
| m | 25 | 0.348 / 0.004 | 0.337 / 0.010 | 0.348 / 0.007 | 0.522 / 0.004 |
| p | 28 | 0.290 / 0.006 | 0.232 / 0.050 | 0.395 / 0.003 | 0.325 / 0.008 |
| short a | 39 | 0.337 / 0.010 | 0.255 / 0.050 | 0.395 / 0.036 | 0.418 / 0.043 |
| sh | 96 | 0.406 / 0.033 | 0.151 / 0.015 | 0.476 / 0.044 | 0.313 / 0.013 |

Durations moved (mostly longer) after 30 steps and the model still emits audio of plausible length; peaks stay very low (under 0.06) as in the untuned probe. Wavs at length scale 1.0 are in `wav/` (gitignored): `tuned_{s,m,p,short_a,sh}_ls1.0.wav`. The ls 1.5 wavs stay on spark in `e0-mech/synth/`.

## Corrections to PLAN 6.3

1. Step 5: `--data.data_type phoneme_ids` is wrong; it is `--data.dataset_type phoneme_ids`.
2. Step 5 will crash at the end of the first epoch on spark unless UTMOS can load. Add before training: `export TORCH_HOME=<folder>`, pre-seed `$TORCH_HOME/hub/tarepan_SpeechMOS_v1.2.0` from `https://codeload.github.com/tarepan/SpeechMOS/zip/refs/tags/v1.2.0`, and `pip install --no-deps torchaudio==2.11.1` into the Piper venv (the `.[train]` extra does not bring torchaudio). Without this the run dies with the `val_mos` MisconfigurationException. If the PLAN wants no UTMOS, a source or callbacks change would be needed (`ModelCheckpoint(monitor="val_mos")` in `src/piper_tts/train/__main__.py` `_default_callbacks`, lines 45-57); `--model.mos_metric none` alone does not fix it.
3. Step 5: add `--data.trim_silence false` for iso clips (the REPORT in probe-piper-untuned says so; PLAN does not list it).
4. Step 5 as written would set `--data.config_path` to a file in `runs/.../`; the folder is created by Piper (worked), fine. The `--data.espeak_voice` flag is still required even in phoneme-id mode (we passed it; not tested without).
5. Step 7: the ONNX export writes only the `.onnx`; the `.onnx.json` is the training config JSON written at fit start (`--data.config_path`), as PLAN says. Confirmed.
6. Step 6/7 checkpoint names are `lightning_logs/version_0/checkpoints/last.ckpt` and `epoch=N-val_mel=X.ckpt`, `epoch=N-val_mos=Y.ckpt` (confirmed). Each ckpt is about 850 MB, so a full run keeps about 11 files and costs about 9 GB, not small. This 2-epoch test left 4.0 GB in `run/`.
7. `max_steps` counts both optimizers: 30 trainer steps = 15 batches. Epoch counting for the "about 150 vocoder passes" warning is by epochs; plan epochs, not steps.
8. The ONNX input names are now verified: `input`, `input_lengths`, `scales` (no `sid`). PLAN's "from memory" note can be closed.
9. Not tested here: 2,000-epoch behaviour, the real `X` iso marker (the stand-in rows have no marker), a Block B/C segmented chain.

## Side effects outside the project folder (disclosure)

Attempt 2's failed UTMOS load updated `~/.cache/torch/hub/trusted_list` (a file in the shared home cache; `~/.cache/torch/hub/` existed or was created by that call; I could not tell which). Nothing was deleted. All later torch hub activity went to `e0-mech/torch-home`. `torchaudio` was installed in `.venv-piper` (inside our folder). pip's cache is `.pipcache` in our folder.

## Left on spark

`~/kamal/phonics-model/e0-mech/` is 4.4 GB: `run/` 4.0 GB (checkpoints), `torch-home/` 393 MB (UTMOS weights, reusable), `export/` 61 MB, `data/` 7 MB, `synth/` 0.4 MB, logs and scripts.
