"""speechocean762 (children + adults, Mandarin-L1 English readers) -> phone segments for our 47 sounds.
Alignments: reused from the sound-checker project (HuBERT phone-CTC, results/phone_hubert-en.jsonl). Phones the experts marked wrong (<1.8) are dropped.
Each stored clip = core phone plus 0.10 s real context on each side; core_off/core_len mark the phone.
   python -I prep_so762.py OUT_PREFIX"""
import sys, os, json, re, collections, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
SG = os.path.expanduser("~/kamal/sound-garden-listen")
out = sys.argv[1]; PADS = int(0.10 * SR); CAP = 30
meta = {}
for l in open(SG + "/data/prep/meta.jsonl"):
    m = json.loads(l); meta[m["id"]] = m
w = PackWriter(out); cnt = collections.Counter(); percap = collections.Counter(); n = 0
for l in open(SG + "/results/phone_hubert-en.jsonl"):
    r = json.loads(l); m = meta[r["id"]]
    a, sr = sf.read(f"{SG}/data/prep/wav/{m['id']}.wav", dtype="float32"); assert sr == SR
    rows = {(x["w"], x["p"]): x for x in r["rows"] if x["t0"] is not None}
    grp = "child" if m["age"] <= 15 else "adult"
    # speaker split inside group so children and adults are both in every split
    sp = spk_split(grp + m["speaker"], fr=(0.75, 0.10))
    for wi, wd in enumerate(m["words"]):
        ph = [re.sub(r"\d", "", p) if p != "AH0" else "AH0" for p in wd["phones"]]
        units = []
        for pi, p in enumerate(ph):
            if (wi, pi) in rows:
                if p == "AH0": sid = "schwa"
                else: sid = ARPA.get(p)
                if sid: units.append((sid, [pi], wd["pacc"][pi]))
            if pi + 1 < len(ph) and (wi, pi) in rows and (wi, pi + 1) in rows:
                q = ARPA_SEQ.get((re.sub(r"\d", "", ph[pi]), re.sub(r"\d", "", ph[pi + 1])))
                if q: units.append((q, [pi, pi + 1], min(wd["pacc"][pi], wd["pacc"][pi + 1])))
        for sid, pis, score in units:
            if score < 1.8: continue
            t0 = rows[(wi, pis[0])]["t0"]; t1 = rows[(wi, pis[-1])]["t1"]
            s, e = int(max(0, t0 - 0.01) * SR), int(min(len(a) / SR, t1 + 0.01) * SR)
            if e - s < 0.04 * SR: continue
            k = (m["speaker"], sid)
            if percap[k] >= CAP: continue
            percap[k] += 1
            seg = np.zeros((e - s) + 2 * PADS, np.float32)
            lo, hi = max(0, s - PADS), min(len(a), e + PADS)
            seg[lo - (s - PADS): lo - (s - PADS) + (hi - lo)] = a[lo:hi]
            w.add(seg, sid=sid, src="so762", spk="so_" + m["speaker"], grp=grp, age=m["age"], split=sp, core_off=PADS, core_len=e - s, utt=m["id"], score=score)
            cnt[(grp, sp)] += 1; n += 1
w.close(); print(n, dict(cnt), "speakers", len({k[0] for k in percap}))
