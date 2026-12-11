"""Make ~13 s clean calm reference clips for candidate target voices. Kokoro (sound-garden-voice venv) and Piper (.venv-piper CLI).
Run: ~/kamal/sound-garden-voice/venv/bin/python gen_refs.py   (writes only inside round2/voices/refs/cand)"""
import os, sys, subprocess, numpy as np, soundfile as sf, glob
V = os.path.expanduser("~/kamal/phonics-model/round2/voices"); OUT = V + "/refs/cand"; os.makedirs(OUT, exist_ok=True)
S = ["The quick brown fox jumps over the lazy dog near the river bank.", "Today we will listen carefully and say each little sound together.",
     "Please sit down, take a deep breath, and look at the picture on the page.", "Every morning the children walk to school and wave to their friends.",
     "A warm cup of tea and a good book make a quiet afternoon feel special."]
which = sys.argv[1]
def cut13(a, sr, parts_len):  # keep whole sentences up to ~14 s
    return a
if which == "kokoro":
    import torch
    from kokoro import KModel, KPipeline
    pipes = {}
    for f in sorted(glob.glob(V + "/kokoro_voices/*.pt")):
        v = os.path.basename(f)[:-3]; lc = v[0]
        if lc not in pipes: pipes[lc] = KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M")
        parts = []; gap = np.zeros(int(.25 * 24000), dtype=np.float32); tot = 0
        for s in S:
            for r in pipes[lc](s, voice=f, speed=1.0):
                if r.audio is not None: parts += [r.audio.numpy(), gap]; tot += len(r.audio) / 24000
            if tot > 11.5: break
        a = np.concatenate(parts[:-1]); sf.write(f"{OUT}/k_{v}.wav", a, 24000); print(v, round(len(a) / 24000, 1), flush=True)
else:
    for m in sorted(glob.glob(V + "/piper/*.onnx")):
        n = os.path.basename(m)[:-5]; parts = []; sr = None
        for i, s in enumerate(S[:4]):
            tmp = f"{V}/work/_p{i}.wav"
            subprocess.run([os.path.expanduser("~/kamal/phonics-model/.venv-piper/bin/piper"), "-m", m, "-f", tmp], input=s.encode(), check=True, capture_output=True)
            y, sr = sf.read(tmp); parts += [y, np.zeros(int(.25 * sr))]
        a = np.concatenate(parts[:-1]); sf.write(f"{OUT}/p_{n}.wav", a, sr); print(n, round(len(a) / sr, 1), flush=True)
