"""Mild class-safe augmentation (the ear-cleared aug_safe/augment.py, imported read-only, same limits and checks) over NEW real clips: vc_aug takes and harvest clips.
usage (.venv-a): augment10.py META_CSV OUTDIR TARGET MAXPER   META_CSV rows = file|speaker|ids (wavs in data/mix/wavs); writes OUTDIR/wavs/aug_*.wav + OUTDIR/metadata_aug_new.csv (passed variants only)
Weighted to rare sounds by augment.py's plan (variants per clip = ceil((TARGET - n)/n), at most MAXPER). Never run on a clip used for scoring: none of these clips is scored (scoring is synthesis)."""
import sys, os, importlib.util, json, csv
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/aug_safe")); sys.dont_write_bytecode = True
import augment as A
META, OUT, TARGET, MAXPER = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
A.SRC = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10/data/mix")
def unique_clips():
    ids, inv = A.load_ids(); seen = {}
    for l in open(META):
        l = l.strip()
        if not l: continue
        f, s, p = l.split("|")
        if f not in seen and p in inv: seen[f] = (s, p, inv[p])
    return seen
A.unique_clips = unique_clips
man, rej, per, by = A.run(TARGET, MAXPER, 3000, 1234, OUT)
rows = [f"{m['file']}|{m['speaker']}|{m['phoneme_ids']}" for m in man if m["checks"]["pass"]]
open(f"{OUT}/metadata_aug_new.csv", "w").write("\n".join(rows) + "\n"); json.dump(man, open(f"{OUT}/manifest_aug_new.json", "w"))
print("generated", len(man), "passed", len(rows), "rejects", dict(rej))
