"""Stage 1 (.venv-piper): ordinary words and short sentences in the BASE voice (alba), phoneme ids by espeak, written to wav + jsonl.
These are only 'keep ordinary speech alive' material; stage 2 converts them to the target voice with Seed-VC.
The 10 test words (cat ship moon dog sun rain bird thin jam queen) are NOT used here."""
import json, os, sys, numpy as np, soundfile as sf, onnxruntime as ort
from piper_tts.phonemize_espeak import EspeakPhonemizer
R = os.path.expanduser("~/kamal/phonics-model"); OUT = f"{R}/round2/speaker_piper/sent"; os.makedirs(f"{OUT}/base", exist_ok=True)
cfg = json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json")); pm = cfg["phoneme_id_map"]
words = "bat bed big box bus cap cup dig fan fish flag frog gum hen hop jug kid leg lip map mop net nut pen pig pot rat red rug sad sit tap ten top van web wig yes zip chip shop thick whale train green house boat tree star milk".split()
sents = ["The cat sat on the mat.", "I see a red bus.", "Look at the big dog.", "She has a green hat.", "We can run and jump.", "The sun is hot today.", "He put the pen in the box.", "A frog sat on a log.", "Can you hear the rain?", "My bag is in the van.", "Let us sing a song.", "The fish swims in the pond.", "Open the book and read.", "Please sit down.", "What is your name?"]
texts = words + sents
ph = EspeakPhonemizer(); sess = ort.InferenceSession(f"{R}/voices/en/en_GB/alba/medium/en_GB-alba-medium.onnx", providers=["CPUExecutionProvider"])
rows = []
for k, t in enumerate(texts):
    s = ph.phonemize("en-gb-x-rp", t); chars = [c for sent in s for c in sent]
    ids = [1, 0]
    for c in chars:
        if c in pm: ids += [pm[c][0], 0]
    ids.append(2)
    np.random.seed(k)
    y = sess.run(None, {"input": np.array([ids], dtype=np.int64), "input_lengths": np.array([len(ids)], dtype=np.int64), "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32)})[0].squeeze()
    p = f"{OUT}/base/s{k:03d}.wav"; sf.write(p, y, 22050)
    rows.append({"id": f"sent{k:03d}", "path": p, "text": t, "ids": ids, "sid": "sentence", "dur": len(y) / 22050})
with open(f"{OUT}/sent_src.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), sum(r["dur"] for r in rows))
