import os, numpy as np, soundfile as sf, sys
sys.argv = ["x", "kokoro"]; V = os.path.expanduser("~/kamal/phonics-model/round2/voices")
exec(open(V + "/scripts/gen_long.py").read().split("V16 = ")[0])
from kokoro import KPipeline
for v, lc in (("af_jessica", "a"), ("bf_lily", "b")):
    p = KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M"); parts = []; gap = np.zeros(int(.25 * 24000), dtype=np.float32)
    for s in S:
        for x in p(s, voice=f"{V}/kokoro_voices/{v}.pt", speed=1.0):
            if x.audio is not None: parts += [x.audio.numpy(), gap]
    sf.write(f"{V}/refs/long/_raw_k_{v}.wav", np.concatenate(parts[:-1]), 24000)
