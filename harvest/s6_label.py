"""Step 6: label candidate segments with >=2 agreeing cues; write cands/<id>.json (accepted, check, reject piles).
Cues: O = order/chapter position from plan/<id>.json; W = next spoken word (Whisper) contains the sound (CMUdict);
P = wav2vec2 espeak phone string contains the sound; A = acoustic class check (gates.py voicing / centre of gravity), only for s sh h m n ng.
T = Whisper wrote this one letter for the segment (matches the sound's usual letter).
Accept = O + P (or A, or T+W); W alone never accepts (Whisper word times drift)  (mode order/chapters)  |  W + P on the same sid (mode free).
usage: python s6_label.py ID ...   (spark, .venv-h)"""
import os, sys, json
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/eval"))
import numpy as np, soundfile as sf
import gates
from s4_segment import phone_scores
from sidmap import SID, IPA2SID, dec_has, word_has, arpa
NAME_OK = gates.NAME_IS_SOUND
INTERJ = {"ah", "uh", "um", "mm", "hm", "hmm", "er", "eh", "oh", "ooh", "aw", "ow", "huh", "mmm", "ha", "ahh", "ugh", "aah", "uhh"}
LET = gates.LETTER_NAMES
LETSID = {"b": "stop-b", "c": "stop-ck", "k": "stop-ck", "d": "stop-d", "f": "cons-f", "g": "stop-g", "h": "cons-h", "j": "stop-j", "l": "cons-l",
          "m": "cons-m", "n": "cons-n", "p": "stop-p", "r": "cons-r", "s": "cons-s", "t": "stop-t", "v": "cons-v", "w": "cons-w", "y": "cons-y", "z": "cons-z",
          "a": "short-a", "e": "short-e", "i": "short-i", "o": "short-o", "u": "short-u"}
def clean(w): return w.strip(".,!?;:'\"- ").lower()
def isword(w):
    # single letters are what Whisper writes for a bare sound: inconclusive, used as cue T instead. Longer letter names and dictionary words are rejects.
    w = clean(w)
    return len(w) > 1 and w not in INTERJ and (w in LET or arpa(w) is not None)
def acoustic(y, t0, t1, sid):
    """A cue: only for discriminative sounds. returns True/False/None"""
    seg = y[int(max(0, t0 - .04) * 22050): int((t1 + .04) * 22050)]
    if sid not in ("cons-s", "digraph-sh") or len(seg) < 3000: return None
    m = gates.measure(seg)
    if sid == "cons-s": f, P = gates.spectrum(m["seg"]); return float((f * P).sum() / (P.sum() + 1e-12)) >= 4000 and m["voiced_frac"] < .4
    if sid == "digraph-sh": f, P = gates.spectrum(m["seg"]); c = float((f * P).sum() / (P.sum() + 1e-12)); return 2000 <= c <= 4500 and m["voiced_frac"] < .4
    if sid == "cons-h": return m["voiced_frac"] < .3
    return m["voiced_frac"] > .7
def run(vid):
    plan = json.load(open(f"plan/{vid}.json"))
    S = json.load(open(f"segs/{vid}.json")); W = json.load(open(f"words/{vid}.json"))
    y, _ = sf.read(f"audio/{vid}.wav", dtype="float32")
    skip = plan.get("skip", [])
    cand = []
    out = {"accepted": [], "check": [], "reject": []}
    if plan["mode"] == "slots":
        # one item per group of segments separated by gaps >= group_gap; clip = the real segments (>= 0.08 s) of the group, closures < 0.35 s bridged
        lo, hi = plan.get("range", [0, 1e9]); G = plan.get("group_gap", 1.2)
        if plan.get("auto_range"):  # sounds start after the intro word "started" and end at "excellent"/"well done"
            st = [w["t1"] for w in W if w["w"].startswith("started")]; en = [w["t0"] for w in W if w["w"].startswith(("excellent", "well", "bye"))]
            lo = (st[0] + 0.2) if st else lo; hi = (en[-1] if not en else min(e for e in en if e > lo)) if en else hi
        def mk(G):
            groups, cur = [], []
            for s in S:
                if not (lo <= s["t0"] <= hi): continue
                cur.append(s)
                if s["gap_after"] >= G: groups.append(cur); cur = []
            if cur: groups.append(cur)
            return groups
        groups = mk(G)
        if len(groups) != len(plan["order"]):  # look for a gap threshold that yields exactly the expected number of items
            ok = [g for g in np.arange(0.6, 3.0, 0.05) if len(mk(g)) == len(plan["order"])]
            if ok: G = float(np.median(ok)); groups = mk(G); print(vid, "group_gap tuned to", round(G, 2), "(%d matching values)" % len(ok))
        plan["n_groups"] = len(groups)
        S = []
        for g in groups:
            real = [x for x in g if x["t1"] - x["t0"] >= 0.08]
            if not real: S.append(None); continue
            sp = [real[0]]
            for x in real[1:]:
                if x["t0"] - sp[-1]["t1"] < 0.35: sp[-1] = dict(sp[-1], t1=x["t1"], gap_after=x["gap_after"])
                else: sp.append(x)
            x = max(sp, key=lambda z: z["t1"] - z["t0"])
            a = int(max(0, x["t0"] - 0.1) * 22050); b = int((x["t1"] + 0.1) * 22050)
            x = dict(x, ph=phone_scores(y[a:b]), slot=True, gap_before=max(x.get("gap_before", 1), 0.3))
            S.append(x)
        print(vid, "slots: groups", len(groups), "expected", len(plan["order"]))
        if len(groups) == len(plan["order"]):
            for k, x in enumerate(S):
                if x is not None: x["slot_idx"] = k
        elif abs(len(groups) - len(plan["order"])) <= 5:
            plan["mode"] = "order"; plan["approx"] = True  # counts differ: align by monotone DP, cues must then carry the label
            S = [x for x in S if x is not None]
        else: raise SystemExit(f"{vid}: group count {len(groups)} vs {len(plan['order'])} items: not aligned, source skipped")
    for s in S:
        if s is None: continue
        d = s["t1"] - s["t0"]
        if not (0.15 <= d <= 1.6) or "ph" not in s: continue
        if any(a <= s["t0"] <= b for a, b in skip): continue
        if s["gap_before"] < 0.2 or s["gap_after"] < 0.2: continue
        # Whisper word times drift by ~0.3 s, so overlap is tested with slack on the word side
        ov = [w for w in W if min(w["t1"] + 0.25, s["t1"]) - max(w["t0"] - 0.25, s["t0"]) > 0.4 * d]
        s["words"] = [w["w"] for w in ov]
        s["nextw"] = next((w["w"] for w in W if w["t0"] >= s["t1"] + 0.15 and w["t0"] - s["t1"] < 2.5), "")
        cand.append(s)
    def cues(s, sid, y=y):
        c = []
        if sid not in SID: return c
        if len(clean(s["nextw"])) >= 3 and word_has(s["nextw"], sid): c.append("W")
        toks = [d for d in s["ph"] if d[0] != "ʔ"]
        if len(toks) <= 2 and dec_has(toks, sid): c.append("P")  # strict: a bare sound decodes to 1-2 phones; words decode to more
        if any(LETSID.get(clean(w)) == sid for w in s["words"]): c.append("T")
        a = acoustic(y, s["t0"], s["t1"], sid)
        if a: c.append("A")
        return c
    assign = {}
    if plan["mode"] == "chapters":
        for i, s in enumerate(cand):
            ch = [c for c in plan["chapters"] if c[0] <= s["t0"] < c[1]]
            if ch: assign[i] = ch[0][2]
    elif plan["mode"] == "slots":
        for i, s in enumerate(cand): assign[i] = plan["order"][s["slot_idx"]]
    elif plan["mode"] == "single":  # whole video is about one sound (title); several possible ids -> the one the phone string supports, else none
        for i, s in enumerate(cand):
            ok = [sid for sid in plan["sids"] if "P" in cues(s, sid)]
            if len(plan["sids"]) == 1: assign[i] = plan["sids"][0]
            elif len(ok) == 1: assign[i] = ok[0]
    elif plan["mode"] == "order":
        L = plan["order"]; n = len(cand); NEG = -1e9
        sc = [[len(cues(s, sid)) for sid in L] for s in cand]
        f = [[NEG] * (len(L) + 1) for _ in range(n + 1)]; bp = {}
        for j in range(len(L) + 1): f[0][j] = -0.1 * j
        for i in range(1, n + 1):
            for j in range(len(L) + 1):
                best, how = f[i - 1][j], ("skip", j)
                for jp in range(0, j + 1):
                    if j == 0: break
                    v = f[i - 1][jp] + (sc[i - 1][j - 1] if sc[i - 1][j - 1] >= 1 else -0.5) - 0.1 * (j - jp - (jp != j)) * (j - jp > 1)
                    if v > best: best, how = v, ("take", jp)
                f[i][j] = best; bp[(i, j)] = how
        j = max(range(len(L) + 1), key=lambda j: f[n][j]); i = n
        while i > 0:
            how = bp[(i, j)]
            if how[0] == "take": assign[i - 1] = L[j - 1]; j = how[1]
            i -= 1
    for i, s in enumerate(cand):
        rec = {"t0": s["t0"], "t1": s["t1"], "gap_before": s["gap_before"], "gap_after": s["gap_after"], "level_db": s["level_db"],
               "dec": " ".join(d[0] for d in s["ph"]), "words": s["words"], "nextw": s["nextw"]}
        if plan["mode"] == "free":
            best = [sid for sid in SID if "W" in cues(s, sid) and "P" in cues(s, sid)]
            sid = best[0] if len(best) == 1 else None
            cs = ["W", "P"] if sid else []
            if sid: rec["order_cue"] = None
        else:
            sid = assign.get(i); cs = (["O~" if plan.get("approx") else "O"] + cues(s, sid)) if sid else []
        rec["sid"] = sid; rec["cues"] = cs
        bad = [w for w in s["words"] if isword(w) and not (sid in NAME_OK and w in LET)]
        if bad: rec["why"] = "word_or_letter_name:" + ",".join(bad); out["reject"].append(rec)
        elif sid and len(cs) >= 2 and (("P" in cs) or ("A" in cs) or ("T" in cs and ("W" in cs or (plan["mode"] in ("slots", "single") and not sid.startswith(("short", "long"))))) or plan["mode"] == "free"): out["accepted"].append(rec)
        elif sid: out["check"].append(rec)
        else: out["reject"].append(dict(rec, why="no_label"))
    os.makedirs("cands", exist_ok=True); json.dump(out, open(f"cands/{vid}.json", "w"))
    print(vid, {k: len(v) for k, v in out.items()}, "of", len(cand), "candidates")
for v in sys.argv[1:]: run(v)
