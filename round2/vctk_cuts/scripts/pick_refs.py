import json, os, collections, shutil, soundfile as sf, random
R = os.path.expanduser("~/kamal/phonics-model/round2"); M = R + "/speaker_r10/data/mix"
ids = json.load(open(R + "/speaker_piper/scripts/ids2.json")); key = {" ".join(map(str, v[2:])): k for k, v in ids.items()}
by = collections.defaultdict(dict)
for l in open(M + "/metadata_iso.csv"):
    f, s, p = l.rstrip().split("|"); p = p.split()
    if s.startswith("iso_alice"): continue
    body = " ".join(p[4:]); sid = key.get(body)
    if sid: by[sid][f] = s
out = {}; os.makedirs("work/refs", exist_ok=True)
for sid, d in sorted(by.items()):
    c = []
    for f, s in d.items():
        i = sf.info(f"{M}/wavs/{f}"); c.append((abs(i.duration - 0.7), f, s, i.duration))
    c.sort(key=lambda x: (not x[2].startswith(("iso_v", "iso_chaski")), x[0])); _, f, s, du = c[0]; shutil.copy(f"{M}/wavs/{f}", f"work/refs/{sid}.wav"); out[sid] = dict(file=f, speaker=s, dur=round(du, 2), n=len(d))
json.dump(out, open("work/refs/refs.json", "w"), indent=1); print(len(out), sorted(set(ids) - set(out)))
