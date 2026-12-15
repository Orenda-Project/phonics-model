"""Build the approved set after Kamal's ear review.
  approve.py pool CUTDIR NPROC      -> CUTDIR/gate_{i}.jsonl : candidates that need a v6 top-1 check (scored by score_cands.py)
  approve.py final CUTDIR S6.jsonl OUTROOT -> wavs_approved/, manifest_approved.jsonl, metadata_cuts_approved.csv, REPORT_approved.md"""
import os, sys, json, glob, collections, statistics as st
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cut as C
R = os.path.expanduser("~/kamal/phonics-model/round2")
EAR = {"aw-au", "digraph-th-voiced", "cons-z", "digraph-ng", "digraph-zh", "stop-p", "stop-ck", "stop-b", "stop-t", "stop-d", "stop-g", "stop-j", "digraph-ch", "cons-m", "cons-f", "cons-y"}
GATED = {"digraph-th-quiet", "r-or", "short-o", "schwa", "r-ar", "r-er", "r-ear", "r-air", "short-u", "short-i"}
EXCLUDE_SOUND = {"cons-w"}
EXCLUDE_CUT = {("p326_010", "finds", "cons-f"), ("p303_113", "york", "cons-y")}   # the two individual cuts marked wrong by ear
ENGLISH_ONLY = {"aw-au", "short-o", "r-ar", "r-or", "r-er", "r-ear", "r-air", "r-ure"}
ENGLISH = {"English", "British"}
CAP, PER_SPK = 150, 4
def load(D):
    c = [json.loads(l) for f in sorted(glob.glob(D + "/cands_*.jsonl")) for l in open(f)]
    out = []
    for r in c:
        if not r["checks"]["pass"] or r["sound"] in EXCLUDE_SOUND or (r["utt"], r["word"], r["sound"]) in EXCLUDE_CUT: continue
        if r["sound"] in ENGLISH_ONLY and r["accent"] not in ENGLISH: continue
        out.append(r)
    return c, out
def rank(r): return r["dur"] + 0.05 * (r["stress"] > 0) + 0.05 * (r["position"] in ("pre_pause", "post_pause")) + 0.1 * r["conf"]
def pick(L, per, cap):
    sp = collections.Counter(); k = []
    for r in sorted(L, key=rank, reverse=True):
        if sp[r["speaker"]] >= per or len(k) >= cap: continue
        sp[r["speaker"]] += 1; k.append(r)
    return k
if sys.argv[1] == "pool":
    D, N = sys.argv[2], int(sys.argv[3]); _, ok = load(D); by = collections.defaultdict(list)
    for r in ok:
        if r["sound"] in GATED: by[r["sound"]].append(r)
    keep = []
    for s, L in by.items(): keep += pick(L, 8, 400)
    outs = [open(f"{D}/gate_{i}.jsonl", "w") for i in range(N)]
    for i, r in enumerate(keep): outs[i % N].write(json.dumps(r, ensure_ascii=False) + "\n")
    print({s: len(L) for s, L in by.items()}, "to score", len(keep))
else:
    import soundfile as sf, pyloudnorm as pyln
    D, S6F, OUT = sys.argv[2:5]; allc, ok = load(D); s6 = {}
    for l in open(S6F): r = json.loads(l); s6[r["cand"]] = r
    IDS = json.load(open(R + "/speaker_piper/scripts/ids2.json")); ALONE = 250
    by = collections.defaultdict(list); rej = collections.Counter()
    for r in ok:
        if r["sound"] in GATED:
            s = s6.get(r["cand"])
            if s is None: rej["gated_unscored"] += 1; continue
            if s["v6_top1"] != r["sound"]: rej["v6_top1_differs"] += 1; continue
        by[r["sound"]].append(r)
    os.makedirs(OUT + "/wavs_approved", exist_ok=True)
    for f in glob.glob(OUT + "/wavs_approved/*.wav"): os.remove(f)
    meter = pyln.Meter(22050); rows = []; man = []
    for sid in sorted(by):
        for n, c in enumerate(pick(by[sid], PER_SPK, CAP)):
            y, sr = sf.read(f"{D}/cand_wavs/{c['cand']}", dtype="float32")
            t = np.tile(y, int(np.ceil(0.6 * sr / len(y)))) if len(y) < 0.6 * sr else y
            try: lu = meter.integrated_loudness(t)
            except Exception: lu = -99
            g = 10 ** ((-18 - lu) / 20) if np.isfinite(lu) and lu > -70 else 1.0
            y2 = y * g; pk = np.abs(y2).max(); mode = "lufs"
            if pk > 0.9: y2 = y2 * (0.9 / pk); mode = "lufs_peak_capped"
            fn = f"vctka_{sid}_{n:03d}.wav"; sf.write(f"{OUT}/wavs_approved/{fn}", y2, 22050, subtype="PCM_16")
            s = IDS[sid]; ids = " ".join(map(str, s[:2] + [ALONE, 0] + s[2:])); rows.append(f"{fn}|vctk_{c['speaker']}|{ids}")
            basis = "ear_confirmed_class" if sid in EAR else ("v6_top1_agree" if sid in GATED else "unmarked_class"); v = s6.get(c["cand"])
            man.append(dict(file=fn, utterance=c["utt"] + ".wav", speaker=f"vctk_{c['speaker']}", gender=c["gender"], accent=c["accent"], sound=sid, word=c["word"], position=c["position"], espeak_unit=c["unit"], stress=c["stress"],
                            start=c["start"], end=c["end"], cut_len_s=c["dur"], span=c.get("span"), label=c["label"], basis=basis, norm=mode, loudness_in_lufs=round(float(lu), 1), align_conf=c["conf"], align_mode=c["mode"],
                            checks=c["checks"], voiced_frac=c["voiced_frac"], centroid=c["centroid"], v6_ver=v["v6_ver"] if v else None, v6_top1=v["v6_top1"] if v else None))
    open(OUT + "/manifest_approved.jsonl", "w").write("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in man))
    open(OUT + "/metadata_cuts_approved.csv.tmp", "w").write("".join(r + "\n" for r in rows))
    # before = batch-1 set heard by Kamal (old design), after = this set
    old = collections.defaultdict(list)
    for l in open(OUT + "/batch1_ear_reviewed/manifest.jsonl"): m = json.loads(l); old[m["sound"]].append(m["dur"])
    new = collections.defaultdict(list); spk = collections.defaultdict(set); basis = {}
    for m in man: new[m["sound"]].append(m["cut_len_s"]); spk[m["sound"]].add(m["speaker"]); basis[m["sound"]] = m["basis"]
    pool = collections.Counter(c["sound"] for c in ok); allcount = collections.Counter(c["sound"] for c in allc if c["checks"]["pass"])
    tr = ["| sound | basis | passed checks (all) | eligible | kept | speakers | median s before (batch 1) | median s after | share >= 0.16 s |", "|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(IDS):
        if s in EXCLUDE_SOUND or s not in new:
            tr.append(f"| {s} | {'excluded by ear (3 of 3 wrong)' if s in EXCLUDE_SOUND else 'none'} | {allcount[s]} | {pool[s]} | 0 | 0 | {st.median(old[s]) if old[s] else 0:.3f} | - | - |"); continue
        n = new[s]; tr.append(f"| {s} | {basis[s]} | {allcount[s]} | {pool[s]} | {len(n)} | {len(spk[s])} | {st.median(old[s]) if old[s] else 0:.3f} | {st.median(n):.3f} | {sum(x >= .16 for x in n)/len(n):.2f} |")
    spans = collections.Counter(m["span"] for m in man)
    rep = f"""# Approved set report (machine-made; batch 1 reviewed by ear, the rest not)
Rules from Kamal's review: cons-w excluded; two wrong cuts dropped (finds / york); ear-confirmed sounds keep all cuts passing machine checks; hard classes {sorted(GATED)} keep only cuts where the v6 top-1 equals the label; r-vowels, aw-au and short-o only from English and British accent speakers (Scottish, Irish, American, Canadian, Indian, Welsh, South African, Australian, New Zealand dropped for these). Caps: {CAP} per sound, {PER_SPK} per speaker per sound.
Length fix: the cut is now the FULL aligned phone span (+5 ms each side) when it passes the machine checks, else the old 70 percent core plus context. Ranking is longest first (duration, then stress, then pause position, then aligner confidence). Stops and affricates stay burst-only. No time stretching.
Kept {len(man)} cuts from {len({m['utterance'] for m in man})} utterances, {len({m['speaker'] for m in man})} speakers. Span kinds: {dict(spans)}. Gate rejects: {dict(rej)}.
Unmarked-by-ear classes (s sh v h n l r, vowels except the gated ones) were not v6 scored (v6_ver null in the manifest).

""" + "\n".join(tr) + "\n"
    open(OUT + "/REPORT_approved.md", "w").write(rep); print(rep)
