"""metadata_Y8.csv = metadata_Y with the full VCTK sentences (p###_###.wav, flag 251) cut to 10% (seed 0); cut-outs, words, alone clips untouched, no oversampling. Idea 12-18: Y6 (25%) beat Y3 (all sentences); is less better?"""
import re, random, os
D = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10/data/mix"); random.seed(0)
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_Y.csv")]; sent = [i for i, l in enumerate(rows) if re.match(r"^p\d+_\d+\.wav\|", l)]
drop = set(sent) - set(random.sample(sent, len(sent) // 10)); out = [l for i, l in enumerate(rows) if i not in drop]
open(f"{D}/metadata_Y8.csv", "w").write("\n".join(out) + "\n"); print("Y", len(rows), "sentences", len(sent), "kept", len(sent) - len(drop), "-> Y8", len(out))
