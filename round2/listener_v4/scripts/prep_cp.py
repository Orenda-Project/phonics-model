"""Common Phone (CC0) English -> phone segments (MFA IPA alignments, many speakers). Per speaker per sound capped.
   python -I prep_cp.py SHARD_DIR OUT_PREFIX"""
import sys, os, io, json, glob, collections, numpy as np, soundfile as sf, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
shards, out = sys.argv[1:3]; PADS = int(0.10 * SR); CAP = 12; MAXCLS = 6000
w = PackWriter(out); cnt = collections.Counter(); percap = collections.Counter(); clscnt = collections.Counter(); spks = set(); skipped = collections.Counter()
for fn in sorted(glob.glob(shards + "/*.parquet")):
    f = pq.ParquetFile(fn)
    for g in range(f.metadata.num_row_groups):
        langs = f.read_row_group(g, columns=["language"]).column(0).to_pylist()
        if "en" not in langs: continue
        t = f.read_row_group(g).to_pylist()
        for r in t:
            if r["language"] != "en": continue
            a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if a.ndim > 1: a = a.mean(1)
            if sr != SR:
                from math import gcd; import scipy.signal as ss; gg = gcd(SR, sr); a = ss.resample_poly(a, SR // gg, sr // gg).astype(np.float32)
            spk = "cp_" + r["speaker"][:12]; sp = spk_split(spk)
            L = [(x["start"], x["end"], x["symbol"]) for x in r["labels"]]
            units = []
            for i, (s0, s1, sym) in enumerate(L):
                sid = IPA.get(sym)
                if sid: units.append((sid, s0, s1))
                else: skipped[sym] += 1
                if i + 1 < len(L) and (sym, L[i + 1][2]) in IPA_SEQ and abs(L[i + 1][0] - s1) < 0.02:
                    units.append((IPA_SEQ[(sym, L[i + 1][2])], s0, L[i + 1][1]))
            for sid, s0, s1 in units:
                s, e = int(max(0, s0 - 0.005) * SR), int(min(len(a) / SR, s1 + 0.005) * SR)
                if e - s < 0.03 * SR or e - s > 1.0 * SR: continue
                if percap[(spk, sid)] >= CAP or (sp == "train" and clscnt[sid] >= MAXCLS): continue
                percap[(spk, sid)] += 1; clscnt[sid] += 1
                seg = np.zeros((e - s) + 2 * PADS, np.float32)
                lo, hi = max(0, s - PADS), min(len(a), e + PADS)
                seg[lo - (s - PADS): lo - (s - PADS) + (hi - lo)] = a[lo:hi]
                w.add(seg, sid=sid, src="cp", spk=spk, grp="adult", age=r["age"], split=sp, core_off=PADS, core_len=e - s, utt=r["audio"]["path"], score=2.0)
                cnt[sp] += 1; spks.add((spk, sp))
    print(fn, dict(cnt), flush=True)
w.close(); print(dict(cnt), "speakers", collections.Counter(s for _, s in spks), "unmapped", skipped.most_common(12))
