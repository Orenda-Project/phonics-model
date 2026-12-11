"""Step 6c: cue S = on-screen text. For each order/slot-labelled item cut 3 low-res frames (start, middle, end of the sound), OCR them (easyocr, letters only),
and compare the grapheme shown with the label. Agree -> cue S (promotes check -> accepted when an order cue exists). A confident different grapheme -> reject (ocr_conflict).
usage: python s6c_ocr.py ID ...   (needs video/ID.* from s3b_frames.py)"""
import os, sys, json, subprocess, glob, tempfile, collections
import imageio_ffmpeg, easyocr
from sidmap import dec_has
ff = imageio_ffmpeg.get_ffmpeg_exe()
GR = {"s": ["cons-s"], "a": ["short-a"], "t": ["stop-t"], "p": ["stop-p"], "i": ["short-i"], "n": ["cons-n"], "m": ["cons-m"], "d": ["stop-d"], "g": ["stop-g"], "o": ["short-o"],
      "c": ["stop-ck"], "k": ["stop-ck"], "ck": ["stop-ck"], "e": ["short-e"], "u": ["short-u"], "r": ["cons-r"], "h": ["cons-h"], "b": ["stop-b"], "f": ["cons-f"], "ff": ["cons-f"],
      "l": ["cons-l"], "ll": ["cons-l"], "ss": ["cons-s"], "j": ["stop-j"], "v": ["cons-v"], "w": ["cons-w"], "x": ["extra-x"], "y": ["cons-y"], "z": ["cons-z"], "zz": ["cons-z"],
      "qu": ["extra-qu"], "q": ["extra-qu"], "ch": ["digraph-ch"], "sh": ["digraph-sh"], "th": ["digraph-th-quiet", "digraph-th-voiced"], "ng": ["digraph-ng"],
      "ai": ["long-a"], "ay": ["long-a"], "ee": ["long-e"], "ea": ["long-e"], "igh": ["long-i"], "oa": ["long-o"], "oo": ["long-oo", "short-oo"], "ar": ["r-ar"], "or": ["r-or"],
      "ur": ["r-er"], "ir": ["r-er"], "er": ["r-er", "schwa"], "ow": ["ow-ou", "long-o"], "ou": ["ow-ou"], "oi": ["oi-oy"], "oy": ["oi-oy"], "ear": ["r-ear"], "air": ["r-air"],
      "ure": ["r-ure"], "aw": ["aw-au"], "ew": ["long-oo"], "ue": ["long-oo"]}
reader = easyocr.Reader(["en"], gpu=True, verbose=False, model_storage_directory=os.path.expanduser("~/kamal/phonics-model/hf-cache/easyocr"))
def ocr_at(vfile, t, tmp):
    p = os.path.join(tmp, "f.png")
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", f"{max(t,0):.2f}", "-i", vfile, "-frames:v", "1", "-vf", "scale=640:-1", p])
    if not os.path.exists(p): return []
    res = reader.readtext(p, allowlist="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", detail=1)
    os.remove(p)
    return [(t_.lower().strip(), c) for _, t_, c in res if c > 0.3 and t_.strip()]
for vid in sys.argv[1:]:
    vf = glob.glob(f"video/{vid}.*"); vf = [f for f in vf if not f.endswith(".part")]
    if not vf: print(vid, "no video"); continue
    c = json.load(open(f"cands/{vid}.json")); new = {"accepted": [], "check": [], "reject": c["reject"]}
    plan = json.load(open(f"plan/{vid}.json")); n_s = n_c = 0
    with tempfile.TemporaryDirectory() as tmp:
        if plan["mode"] == "ocr":  # no order known: the grapheme on screen proposes the label; P (strict phone string) or T (Whisper letter) must agree
            keep = []
            for r in c["reject"]:
                if r.get("why") != "no_label": keep.append(r); continue
                seen = []
                for t in (r["t0"] + 0.05, (r["t0"] + r["t1"]) / 2, r["t1"] - 0.02): seen += [w for w, _ in ocr_at(vf[0], t, tmp)]
                r["ocr"] = sorted(set(seen))[:6]
                cnt = collections.Counter(w for w in seen if w in GR)
                if not cnt: keep.append(r); continue
                g = cnt.most_common(1)[0][0]
                toks = [[x, 1.0] for x in r["dec"].split() if x != "ʔ"]
                sids = [s for s in GR[g] if len(toks) <= 2 and dec_has(toks, s)] or ([GR[g][0]] if len(GR[g]) == 1 else [])
                if len(sids) != 1: keep.append(r); continue
                sid = sids[0]; cs = ["S"]
                if len(toks) <= 2 and dec_has(toks, sid): cs.append("P")
                if any(len(w) == 1 and w in GR and sid in GR[w] for w in r["words"]): cs.append("T")
                r.update(sid=sid, cues=cs); r.pop("why", None)
                (new["accepted"] if len(cs) >= 2 else new["check"]).append(r); n_s += 1
            new["reject"] = keep
            for pile in ("accepted", "check"):
                for r in c[pile]: new[pile].append(r)
            json.dump(new, open(f"cands/{vid}.json", "w")); print(vid, "ocr-mode:", n_s, {k: len(v) for k, v in new.items()}, flush=True); continue
        for pile in ("accepted", "check"):
            for r in c[pile]:
                if r.get("sid") and r["cues"] and r["cues"][0].startswith("O") and "ocr" not in r:
                    seen = []
                    for t in (r["t0"] + 0.05, (r["t0"] + r["t1"]) / 2, r["t1"] - 0.02):
                        seen += [w for w, _ in ocr_at(vf[0], t, tmp)]
                    r["ocr"] = sorted(set(seen))[:6]
                    hit = any(r["sid"] in GR.get(w, []) for w in seen); other = [w for w in seen if w in GR and r["sid"] not in GR[w]]
                    if hit and "S" not in r["cues"]: r["cues"] = r["cues"] + ["S"]; n_s += 1
                    elif other and not hit: r["why"] = "ocr_conflict:" + ",".join(other[:3]); n_c += 1
                if r.get("why", "").startswith("ocr_conflict"): new["reject"].append(r)
                elif len(r["cues"]) >= 2 and r["cues"][0].startswith("O") and any(x in r["cues"] for x in ("P", "A", "T", "C", "S")): new["accepted"].append(r)
                else: new["check"].append(r)
    json.dump(new, open(f"cands/{vid}.json", "w")); print(vid, "S cue:", n_s, "conflicts:", n_c, {k: len(v) for k, v in new.items()}, flush=True)
