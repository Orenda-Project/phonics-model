"""Collect the clips for the review page and their numbers (run on spark, .venv-a). Writes speaker_r4/listen_raw/<key>/<sid>.wav and listen_cfg.json (input of build_review_page.py, with the abs paths of the spark side replaced later by fetch).
usage: collect_listen.py key=clips.jsonl:row [key=...]   keys: human, readingcraft (refs, auto), then models in order e.g. old_piper new_piper old_tiny new_tiny.
Numbers per clip come from quality_*.jsonl and scores_*.jsonl found next to the clip list (same row name): noise floor (dB), naturalness (UTMOS), machine listener p(intended) and what it heard."""
import os, sys, json, glob, csv, shutil, collections
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H = f"{D2}/speaker_r4"; OUT = f"{H}/listen_raw"
inv = list(csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t"))
LET = {"stop-p": "p", "stop-b": "b", "stop-t": "t", "stop-d": "d", "stop-ck": "c, k, ck", "stop-g": "g", "stop-j": "j, g (gem)", "digraph-ch": "ch", "cons-w": "w", "cons-y": "y", "extra-qu": "qu", "extra-x": "x", "cons-f": "f", "cons-s": "s",
       "digraph-sh": "sh", "digraph-th-quiet": "th (thin)", "cons-v": "v", "cons-z": "z", "digraph-th-voiced": "th (this)", "digraph-zh": "zh (s in measure)", "cons-h": "h", "cons-m": "m", "cons-n": "n", "digraph-ng": "ng", "cons-l": "l", "cons-r": "r",
       "short-a": "a", "short-e": "e", "short-i": "i", "short-o": "o", "short-u": "u", "short-oo": "oo (book)", "long-a": "ai, a-e", "long-e": "ee, ea", "long-i": "igh, i-e", "long-o": "oa, o-e", "long-oo": "oo (moon)", "aw-au": "aw, au", "oi-oy": "oi, oy",
       "ow-ou": "ow, ou", "r-ar": "ar", "r-or": "or", "r-er": "er, ir, ur", "r-ear": "ear", "r-air": "air", "schwa": "a (about)", "r-ure": "ure"}
man = [json.loads(l) for l in open(f"{D2}/data/manifest.jsonl")]
refs = collections.defaultdict(dict)
for r in man:
    if r["kind"] == "real" and r["voice"] in ("rd_t001", "rd_r001"):
        k = "human" if r["voice"] == "rd_t001" else "readingcraft"; refs[r["sid"]].setdefault(k, f"{D2}/data/{r['path']}")
def load_rows(p):
    return {(json.loads(l)["row"], json.loads(l)["sid"]): json.loads(l) for l in open(p)}
models = []; num = {}
for a in sys.argv[1:]:
    key, rest = a.split("=", 1); clips, row = rest.split(":"); cl = load_rows(clips); models.append((key, cl, row))
def find(pattern, row):
    out = {}
    for f in glob.glob(f"{H}/{pattern}"):
        for l in open(f):
            r = json.loads(l)
            if r["row"] == row: out[r["sid"]] = r
    return out
# reference numbers from the real clips
Q0 = {}
for f in [f"{H}/quality_0.jsonl"]:
    for l in open(f):
        r = json.loads(l); Q0[(r["row"], r["sid"])] = r
cfg = {"sounds": []}
for r in inv:
    sid = r["sid"]; s = {"sid": sid, "letters": LET[sid], "example": r["example"], "ipa": r["ipa_uk"], "refs": [], "models": []}
    for k, lab in (("human", "Reference (correct): human teacher take"), ("readingcraft", "Reference (correct): ReadingCraft clip")):
        p = refs[sid].get(k)
        if not p: continue
        os.makedirs(f"{OUT}/{k}", exist_ok=True); shutil.copyfile(p, f"{OUT}/{k}/{sid}.wav"); q = Q0.get((f"real_{k}", sid))
        s["refs"].append({"key": k, "label": lab, "src": f"{OUT}/{k}/{sid}.wav", "note": (f"noise floor {q['floor_db']:.0f} dB, naturalness {q['utmos']:.2f}" if q else "")})
    for key, cl, row in models:
        c = cl.get((row, sid))
        if not c: continue
        os.makedirs(f"{OUT}/{key}", exist_ok=True); shutil.copyfile(c["path"], f"{OUT}/{key}/{sid}.wav")
        Q = find("quality_*.jsonl", row).get(sid); S = find("scores_*.jsonl", row).get(sid); bits = []
        if Q: bits.append(f"noise floor {Q['floor_db']:.0f} dB, naturalness {Q['utmos']:.2f}")
        if S: bits.append(f"machine listener: p={S['v4_p_intended']:.2f}, heard as {S['v4_top3'][0][0]}")
        s["models"].append({"key": key, "label": c.get("label", key), "src": f"{OUT}/{key}/{sid}.wav", "note": "; ".join(bits)})
    cfg["sounds"].append(s)
json.dump(cfg, open(f"{H}/listen_cfg.json", "w"), indent=1); print(len(cfg["sounds"]), "sounds")
