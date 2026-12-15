"""Round 2 step 4: decide. Reads r2/cands/*.json (+ r2/ocr/ID.json S cues if present), keeps a clip only when >= 2 independent cues name the same sound,
v6 does not contradict, and the quality gates pass. Cuts original clips + a -18 LUFS copy. Writes r2/manifest_r2.jsonl (ids/timestamps/labels only, no text) and r2/reject_counts.json.
Grades: A = 2+ cues and v6 verifier p(correct) >= 0.698 (its 10%-false-accept threshold); B = 2+ cues and v6 p in [0.30, 0.698) (kept, flagged).
usage: python r2_select.py [ids ...]   (default: every file in r2/cands)"""
import os, sys, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
from r2_lib import SR, NAME_IS_SOUND, SIDS, lufs_copy
from r2_cand import sources
T_A, T_B = 0.698, 0.30
CHILD_F0 = 300; MAXPER = 8
def decide(r, f0v):
    """returns (sid, agreeing cue types, contradicting cue types, reason or None)"""
    fl = r["flags"]
    if any(f.startswith("word:") for f in fl): return None, [], [], "word_or_example_word"
    if r["dur"] < 0.08: return None, [], [], "too_short"
    cues = dict(r["cues"]); votes = collections.defaultdict(set)
    for c, ss in cues.items():
        for sid in ss: votes[sid].add(c)
    ok = {sid: cs for sid, cs in votes.items() if len(cs) >= 2}
    if not ok: return None, [], [], ("one_cue" if cues else "no_cue")
    v6 = r.get("v6") or {}
    best = sorted(ok, key=lambda s: (-len(ok[s]), -(v6.get("ver", {}).get(s, 0))))
    if len(best) > 1 and len(ok[best[0]]) == len(ok[best[1]]) and abs(v6.get("ver", {}).get(best[0], 0) - v6.get("ver", {}).get(best[1], 0)) < 0.1: return None, [], [], "cue_conflict"
    sid = best[0]; agree = sorted(ok[sid]); contra = sorted(c for c, ss in cues.items() if sid not in ss)
    if len(contra) >= len(agree): return None, agree, contra, "cues_disagree"
    if "letter_name" in fl and sid not in NAME_IS_SOUND: return sid, agree, contra, "letter_name"
    if not v6: return sid, agree, contra, "no_v6"
    if v6["p_nc"] >= 0.5: return sid, agree, contra, "v6_not_a_clean_sound"
    pv = v6["ver"].get(sid, 0)
    if pv < T_B: return sid, agree, contra, "v6_contradicts"
    if r["snr_db"] < 15 or r["level_db"] < 20: return sid, agree, contra, "noisy_or_music"
    return sid, agree, contra, None
def main():
    S = sources(); ids = [a for a in sys.argv[1:] if not a.startswith("--")] or [os.path.basename(f)[:-5] for f in glob.glob("r2/cands/*.json")]
    rej = collections.Counter(); rows = []; pool = []
    for vid in ids:
        p = f"r2/cands/{vid}.json"
        if not os.path.exists(p) or vid not in S: continue
        if S[vid].get("excluded"): rej["source_excluded_title(silent letters, word families, songs, other languages)"] += 1; continue
        d = json.load(open(p)); s = S[vid]; ocr = json.load(open(f"r2/ocr/{vid}.json")) if os.path.exists(f"r2/ocr/{vid}.json") else {}
        child = d["f0_video"] > CHILD_F0; keep = []
        for r in d["cands"]:
            o = ocr.get(f"{r['t0']}_{r['t1']}")
            if o: r["cues"]["S"] = o
            sid, agree, contra, why = decide(r, d["f0_video"]); rej[why or "kept"] += 1
            if why == "one_cue" and r.get("v6") and r["v6"]["p_nc"] < 0.3 and not any(f.startswith("letter_name") for f in r["flags"]):
                one = [(c, ss[0]) for c, ss in r["cues"].items() if len(ss) == 1]
                if one and r["v6"]["ver"].get(one[0][1], 0) >= T_A and r["snr_db"] >= 15:   # exactly one cue, one sound, v6 sure: NOT kept, listed as a pool for later checks
                    pool.append(dict(source=vid, start=r["t0"], end=r["t1"], sid=one[0][1], cue=one[0][0], v6_p=r["v6"]["ver"][one[0][1]], spk=s["spk"], tier=s["tier"], age="child" if child else "adult"))
            if why is None: keep.append((r, sid, agree, contra))
        percnt = collections.Counter(); y = None
        for r, sid, agree, contra in sorted(keep, key=lambda k: -k[0]["v6"]["ver"][k[1]]):
            if percnt[sid] >= MAXPER: rej["per_video_cap"] += 1; continue
            if y is None: y, _ = sf.read(s["wav"], dtype="float32")
            a = max(0, int((r["t0"] - 0.04) * SR)); b = int((r["t1"] + 0.06) * SR); x = y[a:b].copy()
            if (np.abs(x) >= 0.999).mean() > 0.001: rej["clipped"] += 1; continue
            n = int(0.01 * SR); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
            percnt[sid] += 1; cid = f"{vid}_{int(r['t0']*1000)}"
            po = f"r2/clips/{s['spk']}/{sid}/{cid}.wav"; pn = f"r2/clips_n18/{s['spk']}/{sid}/{cid}.wav"
            os.makedirs(os.path.dirname(po), exist_ok=True); os.makedirs(os.path.dirname(pn), exist_ok=True)
            sf.write(po, x, SR, subtype="PCM_16"); xn, l2 = lufs_copy(x); sf.write(pn, xn, SR, subtype="PCM_16")
            pv = r["v6"]["ver"][sid]
            rows.append(dict(clip=cid, source=vid, start=r["t0"], end=r["t1"], dur=round(len(x) / SR, 3), sid=sid, cues=agree, cues_against=contra, n_cues=len(agree), v6_p=pv, v6_top=r["v6"]["top"],
                             v6_p_not_clean=r["v6"]["p_nc"], grade="A" if pv >= T_A else "B", spk=s["spk"], accent=s["accent"], age="child" if child else "adult", f0_video=d["f0_video"], tier=s["tier"],
                             license=s["license"], tier_note=s.get("tier_note"), round=s["round"], lufs_n18=l2, snr_db=r["snr_db"], uh=bool(any(t.endswith(("uh", "ah")) for t in r.get("whisper", [])))))
        print(vid, s["spk"], s["tier"], "kept", sum(percnt.values()), flush=True)
    mode = "a" if os.path.exists("r2/manifest_r2.jsonl") and "--append" in sys.argv else "w"
    old = {}
    if mode == "a":
        for l in open("r2/manifest_r2.jsonl"): x = json.loads(l); old[x["clip"]] = x
    for x in rows: old[x["clip"]] = x
    if mode == "w" and ids and len(ids) < len(glob.glob("r2/cands/*.json")):  # partial rerun: merge, keep other sources
        if os.path.exists("r2/manifest_r2.jsonl"):
            for l in open("r2/manifest_r2.jsonl"):
                x = json.loads(l)
                if x["source"] not in set(ids): old[x["clip"]] = x
    with open("r2/manifest_r2.jsonl", "w") as f:
        for x in old.values(): f.write(json.dumps(x) + "\n")
    with open("r2/pool_one_cue.jsonl", "w") as f:
        for x in pool: f.write(json.dumps(x) + "\n")
    rej["pool_one_cue_strong_v6_not_kept"] = len(pool)
    json.dump(dict(rej), open("r2/reject_counts.json", "w"), indent=1); print(dict(rej)); print("manifest rows", len(old))
if __name__ == "__main__": main()
