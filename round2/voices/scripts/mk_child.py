import os, numpy as np, soundfile as sf, parselmouth
from parselmouth.praat import call
V = os.path.expanduser("~/kamal/phonics-model/round2/voices/refs/cand")
for src, tag, ratio, med in (("k_af_jessica", "c_jessica_hi", 1.18, 265), ("k_bf_lily", "c_lily_hi", 1.28, 305)):
    y, sr = sf.read(f"{V}/{src}.wav"); snd = parselmouth.Sound(y, sr)
    out = call(snd, "Change gender", 75, 600, ratio, med, 1.0, 1.0)
    sf.write(f"{V}/{tag}.wav", out.values.T.squeeze(), int(out.sampling_frequency)); print(tag)
