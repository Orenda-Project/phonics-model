"""Long (~30 s) calm references for the voices kept in refs/voices.json (used as kNN-VC matching set / OpenVoice embedding source, like the owner's *_long.wav).
Run twice: kokoro env for k_ voices, .venv-piper for p_ voices, then .venv-a for c_ (pitch-raised) voices. Writes refs/long/vNN.wav (24 kHz)."""
import os, sys, json, subprocess, numpy as np, soundfile as sf, librosa
V = os.path.expanduser("~/kamal/phonics-model/round2/voices"); os.makedirs(V + "/refs/long", exist_ok=True)
S = ["The quick brown fox jumps over the lazy dog near the river bank.", "Today we will listen carefully and say each little sound together.",
     "Please sit down, take a deep breath, and look at the picture on the page.", "Every morning the children walk to school and wave to their friends.",
     "A warm cup of tea and a good book make a quiet afternoon feel special.", "When you are ready, point to the letter and tell me what you hear.",
     "The little boat drifted slowly across the calm lake as the sun went down.", "We can read a short story together and then talk about the pictures.",
     "Take your time, there is no hurry, and every small step helps you learn.", "Listen to the first sound in the word, then say it out loud again."]
V16 = json.load(open(V + "/refs/voices.json")); mode = sys.argv[1]
def save(v, a, sr):
    a = librosa.resample(np.asarray(a, dtype=np.float32), orig_sr=sr, target_sr=24000) if sr != 24000 else a
    a = a / np.abs(a).max() * 0.9; sf.write(f"{V}/refs/long/{v}.wav", a, 24000); print(v, round(len(a) / 24000, 1), flush=True)
for r in V16:
    c = r["cand"]
    if mode == "kokoro" and c.startswith("k_"):
        from kokoro import KPipeline
        f = f"{V}/kokoro_voices/{c[2:]}.pt"; p = KPipeline(lang_code=c[2], repo_id="hexgrad/Kokoro-82M"); parts = []; gap = np.zeros(int(.25 * 24000), dtype=np.float32)
        for s in S:
            for x in p(s, voice=f, speed=1.0):
                if x.audio is not None: parts += [x.audio.numpy(), gap]
        save(r["voice"], np.concatenate(parts[:-1]), 24000)
    elif mode == "piper" and c.startswith("p_"):
        m = f"{V}/piper/{c[2:]}.onnx"; parts = []; sr = None
        for i, s in enumerate(S):
            tmp = f"{V}/work/_pl.wav"; subprocess.run([os.path.expanduser("~/kamal/phonics-model/.venv-piper/bin/piper"), "-m", m, "-f", tmp], input=s.encode(), check=True, capture_output=True)
            y, sr = sf.read(tmp); parts += [y, np.zeros(int(.25 * sr))]
        save(r["voice"], np.concatenate(parts[:-1]), sr)
    elif mode == "child" and c.startswith("c_"):
        import parselmouth; from parselmouth.praat import call
        base = {"c_jessica_hi": ("jessica", "k_af_jessica", 1.18, 265), "c_lily_hi": ("lily", "k_bf_lily", 1.28, 305)}[c]
        y, sr = sf.read(f"{V}/refs/long/_raw_{base[1]}.wav"); out = call(parselmouth.Sound(y, sr), "Change gender", 75, 600, base[2], base[3], 1.0, 1.0)
        save(r["voice"], out.values.T.squeeze(), int(out.sampling_frequency))
