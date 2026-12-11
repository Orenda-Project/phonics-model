# ENV: spark setup log (M0.2 and M0.3)

Written 2026-12-11. Host `spark` (hostname spark-b508), aarch64, NVIDIA GB10, Python 3.12.3 (system), gcc 13.3.0, cmake 3.28.3 (system). No sudo used. At the start the GPU was about 94% used by someone else's job (5% at the end); only CPU work was run.

All paths are under `~/kamal/phonics-model` on spark. Nothing outside that folder was changed, except that pip's shared download cache `~/.cache/pip` (it existed before) got extra wheels from the first `.venv-a` install.

## `.venv-a` (analysis, system Python 3.12.3)

| package | version |
|---|---|
| torch | 2.15.0+cu132 (CUDA available: True) |
| torchaudio | 2.11.1 |
| onnxruntime | 1.32.0 (CPU provider used) |
| librosa | 1.0.1 |
| praat-parselmouth | 0.4.7 |
| soundfile | 0.14.0 |
| openai-whisper | 20250625 (tiny.pt and base.pt in `whisper-cache/`) |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| numba | 0.68.1 |
| huggingface_hub | 2.7.0 |

torch was installed with plain `pip install torch` (the default aarch64 wheel is the cu13 build). It matches what `~/kamal/sound-garden-voice/venv` uses (torch 2.15.0, torchaudio 2.11.1, onnxruntime 1.32.0, librosa 1.0.1); those folders were only read, not changed.

praat-parselmouth has no aarch64 wheel. The system Python has no `Python.h` (no `python3-dev`, and no sudo). It built once I made a standalone Python 3.12.16 with headers through `uv python install` (kept in `.uv-python/`, venv `.venv-pm/`), and then pip reused the wheel it had built. So parselmouth in `.venv-a` is a locally built wheel.

NOT installed: **Montreal Forced Aligner** (needs conda or Kaldi binaries; skipped as instructed) and the **wav2vec2 espeak phoneme model** (not asked for in this task; nothing blocks it, it is a Hugging Face download).

## `.venv-piper` (Piper training, standalone Python 3.12.16 from `.uv-python/`)

Needed because the system Python lacks headers for Piper's C extension build.

| item | version |
|---|---|
| piper1-gpl | commit `eb3006da1629832352c76345e347ad15346d2155` (main, merge of PR #434, 2026-12-10); `piper-tts` 1.9.0 installed editable from `ext/piper1-gpl` |
| torch | 2.15.0+cu132 (CUDA available: True) |
| lightning / pytorch-lightning | 2.6.6 |
| onnx | 1.23.2 |
| onnxruntime | 1.32.0 |
| librosa | 0.11.0 (Piper pins `<1`) |
| numpy | 2.5.5 |
| Cython | 3.3.2 |
| scikit-build | 0.19.1 |
| cmake (pip) / ninja (pip) | 4.5.1 / 1.13.2 |
| tensorboard | 2.22.0 |
| pysilero-vad | 2.1.1 |
| huggingface_hub | 2.7.0 |

Build: `./build_monotonic_align.sh` (rc 0) and `python3 setup.py build_ext --inplace` (rc 0; the CMake step downloaded and built upstream espeak-ng itself, so no apt package was needed). `import piper_tts`, `piper_tts.train.vits.monotonic_align` and `piper_tts.train.vits.lightning` all import, and `piper --help` runs.

Differences from PLAN 6.3 as written: (1) at this commit there is no `.[train]` extra in `pyproject.toml`; it lives in `setup.py` (`extras_require["train"]`), and `pip install -e '.[train]'` worked unchanged. (2) `sudo apt-get install build-essential cmake ninja-build` was not needed (gcc and cmake exist; ninja came from pip). (3) Python headers were the real blocker; solved with uv's standalone Python.

## Downloaded files

| file | size | where |
|---|---|---|
| base checkpoint `epoch=999-step=376000.ckpt` | 849,329,588 bytes (matches the plan) | `ckpt/en/en_GB/alba/medium/` (plus `config.json`) |
| ONNX voice `en_GB-alba-medium.onnx` | 63,221,984 bytes | `voices/en/en_GB/alba/medium/` |
| voice json `en_GB-alba-medium.onnx.json` | 6,295 bytes | same folder |

ONNX inputs: `input` int64 [batch, phonemes], `input_lengths` int64 [batch], `scales` float32 [3] (noise_scale, length_scale, noise_w). No `sid` input (single speaker). Output `output` float, shape [batch, 1, 1, samples]. Sample rate 22050 (from the json).

## Other state on spark

Disk: 1.3 TB free on `/` at start. Project folder is about 14 GB (the full folder size was reported as 17 GB including caches) (torch and CUDA wheels in three venvs, plus the checkpoint). `uv` is only inside `.venv-piper` (no `~/.local/bin` change). Helper files: `probe.py`, `probe/piper-untuned/`, logs `pipA*.log`, `pipP.log`, `bld*.log`, `.pipcache`, `.tmp`, `.uv-cache`.
