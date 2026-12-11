"""Step 10: self-check. N random accepted clips (default 40, seed 1): Whisper small.en + phone recogniser re-run on the written clip, printed with label cues.
Automatic flags: word (Whisper heard a dictionary word or 2+ letter name), many_phones (decoded 3+ tokens), no_target (decoded phones lack the target).
usage: python s10_selfcheck.py [N] > selfcheck.txt"""
import os, sys, json, random
import soundfile as sf, whisper, librosa
from s4_segment import phone_scores
from sidmap import dec_has, arpa
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
M = [json.loads(l) for l in open("manifest.jsonl")]; random.Random(1).shuffle(M)
w = whisper.load_model("small.en", device="cuda", download_root=os.path.expanduser("~/kamal/phonics-model/whisper-cache"))
for m in M[:n]:
    y, _ = sf.read(m["path"], dtype="float32")
    pad = __import__("numpy").concatenate([__import__("numpy").zeros(4000, "float32"), y, __import__("numpy").zeros(4000, "float32")])
    txt = w.transcribe(librosa.resample(pad, orig_sr=22050, target_sr=16000), language="en", temperature=0, fp16=True)["text"].strip().lower()
    dec = phone_scores(y); toks = [d[0] for d in dec if d[0] != "ʔ"]
    words = [t.strip(".,!?'\" ") for t in txt.split()]
    flags = []
    if any(len(t) > 1 and arpa(t) for t in words): flags.append("word")
    if len(toks) >= 3: flags.append("many_phones")
    if not dec_has(dec, m["sid"]): flags.append("no_target")
    print(f'{m["path"]:34} {m["sid"]:18} cues={"+".join(m["cues"]):8} whisper="{txt}" phones={" ".join(toks)} flags={",".join(flags) or "-"}')
