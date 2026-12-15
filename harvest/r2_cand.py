"""Round 2 step 3: per video -> r2/cands/ID.json: every isolated-sound candidate with ALL cues and the v6 listener's opinion. No keep/reject decision here (r2_select.py decides).
Cues (independent information sources; the same fact seen twice counts once):
  C  chapter / description timestamp / video title (old round-1 plans for single, chapters)  -> sound ids named
  E  the example word spoken next to the sound ("s ... sun", "as in sun"): its first sound by CMUdict (ng, zh, x anywhere); Whisper and captions are ONE cue
  L  the sound written as letters by Whisper / captions (s, sss, sh, mmm); letter NAMES are not a cue, they are a reject flag
  O  fixed order of a chart (round-1 plans only)
  S  on-screen letters at that time (OCR, added later by r2_ocr.py)
 v6 (acoustic, never a label by itself): top sound, p(correct | sound) per sound, p(not a clean sound).
usage: python r2_cand.py ID ... | python r2_cand.py --all-old | --all-new   (spark .venv-h, nice 10)"""
import os, sys, json, re, csv, glob, collections, time
os.environ["HF_HOME"] = os.path.expanduser("~/kamal/phonics-model/hf-cache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
from r2_lib import *
os.makedirs("r2/cands", exist_ok=True); os.makedirs("r2/words", exist_ok=True)
INTERJ = {"ah", "uh", "um", "mm", "hm", "hmm", "er", "eh", "oh", "ooh", "aw", "ow", "huh", "mmm", "ha", "ahh", "ugh", "aah", "uhh", "ay", "ee", "oo", "ar", "or", "tch", "shh", "sh", "pfft", "brr"}
ACC_UK = re.compile(r"british|\buk\b|jolly|read write|\brwi\b|letters and sounds|phase [2-5]|england|oxford|bbc", re.I); ACC_US = re.compile(r"american|\bus\b|\busa\b|fundations|heggerty|common core|kindergarten|first grade", re.I)
PUBLISHER = re.compile(r"jolly phonics|jolly learning|read write inc|ruth miskin|oxford phonics|oxford owl|oxford university press|letters and sounds|jack hartmann|ufli|groovy phonics|fundations|heggerty|phonics hero|twinkl|monster phonics|little wandle|sounds-write|hepplewhite|mr thorne|alphablocks|super simple|cocomelon|reading eggs|starfall|khan academy|\bbbc\b|hooked on phonics|abc mouse|scholastic|pearson|british council|have fun teaching|dreamenglish|lingokids|kids tv", re.I)
EXCL = re.compile(r"silent|word famil|spelling|sound song|sing the|with song|chant|rhyme|czech|german|\bdeu\b|hindi|urdu|spanish|french|korean|japanese|chinese|arabic|englanti|[\u0900-\u097F\uAC00-\uD7AF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF]", re.I)
def accent_of(*texts):
    t = " ".join(x or "" for x in texts); uk, us = bool(ACC_UK.search(t)), bool(ACC_US.search(t))
    return "uk" if uk and not us else "us" if us and not uk else "unk"
def sources():
    """unified source list: round 1 (audio/ ) and round 2 (r2/audio/)"""
    out = {}; old = {r["id"]: r for r in csv.DictReader(open("sources.csv"))}
    chname = {}
    for vid, r in old.items():
        p = f"meta/{vid}.json"; m = json.load(open(p)) if os.path.exists(p) else {}
        ch = [[c["start_time"], c["end_time"], c["title"]] for c in (m.get("chapters") or [])]
        spk = r["speaker_id"]; chname[m.get("channel") or r["channel_label"]] = spk
        out[vid] = dict(id=vid, wav=f"audio/{vid}.wav", tier="research", round="r1", title=m.get("title") or "", description=m.get("description") or "", chapters=ch, spk=spk, accent=r["accent"],
                        license=m.get("license") or "standard (none shown)", ch_real=m.get("channel"))
    chp = "r2/channels.json"; chmap = json.load(open(chp)) if os.path.exists(chp) else {}
    if os.path.exists("r2/meta.jsonl"):
        for l in open("r2/meta.jsonl"):
            m = json.loads(l)
            if m.get("skipped") or m["id"] in out or not os.path.exists(f"r2/audio/{m['id']}.wav"): continue
            cn = m.get("channel") or m["id"]
            if cn in chname: spk = chname[cn]
            else:
                if cn not in chmap: chmap[cn] = "spk_r2_%03d" % (len(chmap) + 1)
                spk = chmap[cn]
            tier = m["tier"]; note = None
            if tier == "cc" and PUBLISHER.search(" ".join([m["title"] or "", cn])): tier, note = "research", "cc label but publisher programme audio: research tier"
            out[m["id"]] = dict(id=m["id"], wav=f"r2/audio/{m['id']}.wav", tier=tier, tier_note=note, excluded=bool(EXCL.search(m["title"] or "")), round="r2", title=m["title"] or "", description=m["description"] or "", chapters=m["chapters"], spk=spk,
                                accent=accent_of(m["title"], m["description"], " ".join(m.get("tags") or [])), license=m["license"], ch_real=cn)
    json.dump(chmap, open(chp, "w"))
    return out
_wm = None
def whisper_words(vid, y):
    p = f"r2/words/{vid}.json"
    if os.path.exists(p): return json.load(open(p))
    global _wm
    import whisper, librosa
    if _wm is None: _wm = whisper.load_model("small.en", device="cuda", download_root=os.path.expanduser("~/kamal/phonics-model/whisper-cache"))
    r = _wm.transcribe(librosa.resample(y.astype("float32"), orig_sr=SR, target_sr=16000), language="en", word_timestamps=True, condition_on_previous_text=False, fp16=True, temperature=0)
    ws = [dict(w=w["word"].strip().lower(), t0=w["start"], t1=w["end"], p=w["probability"]) for sg in r["segments"] for w in sg["words"]]
    json.dump(ws, open(p, "w")); return ws
VTOK = {"ee": ["long-e"], "ay": ["long-a"], "eye": ["long-i"], "oh": ["long-o"], "owe": ["long-o"], "oo": ["long-oo"], "ooh": ["long-oo"], "eh": ["short-e"], "uh": ["short-u", "schwa"], "ah": ["short-o"],
        "aw": ["aw-au"], "ow": ["ow-ou"], "oi": ["oi-oy"], "or": ["r-or"], "ar": ["r-ar"], "are": ["r-ar"], "er": ["r-er"], "err": ["r-er"], "air": ["r-air"], "ear": ["r-ear"], "at": ["short-a"], "it": ["short-i"], "egg": ["short-e"]}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
def wordlike(tok):
    c = clean(tok)
    if len(c) < 2 or c in INTERJ or c in LET or c in VTOK or re.fullmatch(r"(.)\1+h?", c) or re.fullmatch(r"[bcdfghjklmnpqrstvwxyz]{1,2}(uh|ah|a|u|eh)h?", c): return False
    p = cmu_pron(c)
    if p is None: return False
    ph = [x.rstrip("012") for x in p]
    return len(ph) >= 3 or (len(ph) == 2 and ph[0] not in VOWELS)
def lcue(tok):
    """sound ids a token spells as a bare sound (sss, mmm, sh, puh), else set(). Letter names give nothing."""
    c = clean(tok)
    if c in VTOK: return set(VTOK[c])
    if re.fullmatch(r"(.)\1{1,}h?", c): g = c[0]
    elif re.fullmatch(r"([bcdfghjklmnpqrstvwxyz]|sh|ch|th)(uh|ah|u)h?", c): g = re.match(r"([bcdfghjklmnpqrstvwxyz]|sh|ch|th)", c).group(1)
    elif c in ("sh", "th", "ng", "zh", "qu", "ch", "ck"): g = c
    elif len(c) == 1 and c in "bcdfghjklmnpqrstvwxyz": g = c
    else: return set()
    if g == "c": g = "k"
    return set(GR.get(g, []))
def overlaps(ws, t0, t1, slack=0.0):
    d = t1 - t0
    return [w for w in ws if min(w["t1"] + slack, t1) - max(w["t0"] - slack, t0) > 0.3 * min(d, max(w["t1"] - w["t0"], 0.05))]
def chap_sids(chs, t):
    for a, b, title in chs:
        if a <= t < b: return title_sids(title), title
    return set(), None
def run(vid, S):
    s = S[vid]; y, sr = sf.read(s["wav"], dtype="float32"); assert sr == SR
    if y.ndim > 1: y = y.mean(1)
    segs, floor = vad_segments(y, bridge=5)
    W = whisper_words(vid, y); C = caption_words(vid)
    chs = s["chapters"] or description_chapters(s["description"]); chs_src = "chapters" if s["chapters"] else ("description" if chs else None)
    # round-1 plans give the C / O cues of those videos
    plan = json.load(open(f"plan/{vid}.json")) if s["round"] == "r1" and os.path.exists(f"plan/{vid}.json") else None
    title_s = set(); low = s["title"].lower()
    if plan and plan["mode"] == "single": title_s = set(plan["sids"])
    elif not re.search(r"\ball\b|alphabet|chart|\b\d{2}\b|a to z|a-z|vowels|consonants|sounds", low): 
        ts = title_sids(s["title"]); title_s = ts if 0 < len(ts) <= 2 else set()
    if plan and plan["mode"] == "chapters": chs = [[a, b, "SID:" + sid] for a, b, sid in plan["chapters"]]; chs_src = "plan"
    oold = []
    if plan and plan["mode"] in ("order", "slots", "free") and os.path.exists(f"cands/{vid}.json"):
        for pile in json.load(open(f"cands/{vid}.json")).values():
            for r in pile:
                if r.get("sid") and r.get("cues") and str(r["cues"][0]).startswith("O"): oold.append((r["t0"], r["t1"], r["sid"]))
    f0v = f0_median(y[: SR * 240]); cands = []
    for g in segs:
        d = g["t1"] - g["t0"]
        if not (0.08 <= d <= 1.6) or g["gap_before"] < 0.12 or g["gap_after"] < 0.12: continue
        ow = overlaps(W, g["t0"], g["t1"], 0.15); oc = overlaps(C, g["t0"], g["t1"], 0.25)
        toks = [w["w"] for w in ow]; ctoks = [w["w"] for w in oc]
        lw = [w for w in ow if wordlike(w["w"]) and w.get("p", 1) >= 0.6 and (w["t1"] - w["t0"]) > 0.25]
        rec = dict(vid=vid, t0=round(g["t0"], 2), t1=round(g["t1"], 2), dur=round(d, 3), gap_b=round(g["gap_before"], 2), gap_a=round(g["gap_after"], 2), level_db=round(g["level_db"], 1), snr_db=round(g["snr_db"], 1),
                   whisper=toks, caps=ctoks, flags=[])
        if lw: rec["flags"].append("word:" + ",".join(w["w"] for w in lw))
        if any(clean(t) in LET and len(clean(t)) > 1 for t in toks + ctoks): rec["flags"].append("letter_name")
        cues = {}
        # C
        cs, ctitle = chap_sids(chs, (g["t0"] + g["t1"]) / 2)
        if ctitle and ctitle.startswith("SID:"): cs = {ctitle[4:]}
        if cs: cues["C"] = sorted(cs)
        elif title_s: cues["C"] = sorted(title_s)
        # E: the example word spoken as its own short item right next to the sound ("s ... sun", "sun ... s"); Whisper and captions are ONE cue
        def lone_word(stream, lo, hi):
            """content words of the stream inside [lo, hi]; E only when exactly one content word is there"""
            ws = [w for w in stream if w["t1"] > lo and w["t0"] < hi]
            cw = [w for w in ws if clean(w["w"]) not in FUNC and len(clean(w["w"])) >= 2 and not lcue(w["w"])]
            return cw[0]["w"] if len(cw) == 1 and cmu_pron(clean(cw[0]["w"])) else None
        enext, eprev = set(), set(); nx = pv = None
        for stream in (W, C):
            if g["gap_after"] <= 1.3:
                w = lone_word(stream, g["t1"] + 0.02, g["t1"] + min(g["gap_after"], 1.3) + 1.0)
                if w and not nx: nx = w
                if w: enext |= word_sids(w)
            if g["gap_before"] <= 1.3:
                w = lone_word(stream, g["t0"] - min(g["gap_before"], 1.3) - 1.0, g["t0"] - 0.02)
                if w and not pv: pv = w
                if w: eprev |= word_sids(w)
        es = (enext & eprev) if (enext and eprev) else (enext or eprev)
        if enext and eprev and not es: es = set()   # next and previous word disagree: no E
        if es: cues["E"] = sorted(es); rec["nextw"] = [x for x in (nx, pv) if x]
        # L
        ls = set()
        for t in toks + ctoks: ls |= lcue(t)
        if ls: cues["L"] = sorted(ls)
        # O (round-1 order plans)
        osids = sorted({sid for a, b, sid in oold if abs(a - g["t0"]) < 0.25 and abs(b - g["t1"]) < 0.35})
        if osids: cues["O"] = osids
        rec["cues"] = cues
        if cues or True:
            cands.append((rec, g))
    # v6 on every candidate that is not a plain word (words are kept in the file but not scored)
    for rec, g in cands:
        if any(f.startswith("word:") for f in rec["flags"]): continue
        a = max(0, int((g["t0"] - 0.04) * SR)); b = int((g["t1"] + 0.06) * SR); x = y[a:b]
        sc = v6_score(x); ver = sc["ver"]; order = np.argsort(-ver)[:3]
        want = sorted({sid for v in rec["cues"].values() for sid in v})
        rec["v6"] = dict(top=sc["top"], p_top=round(sc["p_top"], 3), p_nc=round(sc["p_not_clean"], 3), best_ver=[[SIDS[i], round(float(ver[i]), 3)] for i in order],
                         ver={sid: round(float(ver[SIDS.index(sid)]), 3) for sid in want})
    json.dump(dict(vid=vid, spk=s["spk"], tier=s["tier"], accent=s["accent"], round=s["round"], f0_video=round(f0v), noise_floor_db=round(floor, 1), chapters_src=chs_src, n_chapters=len(chs),
                   n_segments=len(segs), words_whisper=len(W), words_caps=len(C), cands=[r for r, _ in cands]), open(f"r2/cands/{vid}.json", "w"))
    nc = sum(1 for r, _ in cands if r["cues"]); n2 = sum(1 for r, _ in cands if len(r["cues"]) >= 2)
    return len(segs), len(cands), nc, n2
if __name__ == "__main__":
    S = sources(); args = sys.argv[1:]
    if args and args[0] == "--all-old": ids = [v for v, s in S.items() if s["round"] == "r1" and os.path.exists(s["wav"])]
    elif args and args[0] == "--all-new": ids = [v for v, s in S.items() if s["round"] == "r2"]
    else: ids = args
    for vid in ids:
        if os.path.exists(f"r2/cands/{vid}.json") and "--redo" not in sys.argv: continue
        if vid not in S: print(vid, "not in sources / audio missing"); continue
        t = time.time(); r = run(vid, S); print(vid, S[vid]["spk"], S[vid]["tier"], "segments %d cands %d with-cue %d with-2cues %d" % r, "%.0fs" % (time.time() - t), flush=True)
