"""v6 harvest round 3: more phonics repos on GitHub (isolated sound mp3/m4a), mapped by file name to our 47 ids. Research tier, NOT ear-checked, kept on spark.
   Licences are those stated by the repo (audio terms mostly not stated)."""
import os, sys, json, subprocess, urllib.request, urllib.parse, re, collections
KM = os.path.expanduser("~/kamal/phonics-model"); OUT = os.path.join(KM, "round2/listener_v6/raw/h3"); os.makedirs(OUT, exist_ok=True)
FF = os.path.expanduser("~/kamal/bin/ffmpeg")
G = {"a": "short-a", "e": "short-e", "i": "short-i", "o": "short-o", "u": "short-u", "b": "stop-b", "c": "stop-ck", "d": "stop-d", "f": "cons-f", "g": "stop-g", "h": "cons-h", "j": "stop-j", "k": "stop-ck", "l": "cons-l", "m": "cons-m", "n": "cons-n",
     "p": "stop-p", "r": "cons-r", "s": "cons-s", "t": "stop-t", "v": "cons-v", "w": "cons-w", "x": "extra-x", "y": "cons-y", "z": "cons-z", "q": "extra-qu", "qu": "extra-qu", "kw": "extra-qu", "ch": "digraph-ch", "sh": "digraph-sh", "th": "digraph-th-quiet",
     "dh": "digraph-th-voiced", "th_voiced": "digraph-th-voiced", "ng": "digraph-ng", "ck": "stop-ck", "zh": "digraph-zh", "ai": "long-a", "ay": "long-a", "a_e": "long-a", "ee": "long-e", "igh": "long-i", "ie": "long-i", "i_e": "long-i", "oa": "long-o", "o_e": "long-o", "oe": "long-o",
     "oo_long": "long-oo", "oo_short": "short-oo", "oo-short": "short-oo", "or": "r-or", "ar": "r-ar", "ur": "r-er", "er": "r-er", "ir": "r-er", "air": "r-air", "ear": "r-ear", "ure": "r-ure", "oi": "oi-oy", "oy": "oi-oy", "ow": "ow-ou", "ou": "ow-ou", "au": "aw-au", "aw": "aw-au",
     "schwa": "schwa", "wh": "cons-w", "ff": "cons-f", "ll": "cons-l", "ss": "cons-s", "zz": "cons-z", "short_a": "short-a", "short_e": "short-e", "short_i": "short-i", "short_o": "short-o", "short_u": "short-u", "long_a": "long-a", "long_e": "long-e", "long_i": "long-i", "long_o": "long-o"}
PL = ["short-a", "stop-b"]
TPL = {16: "short-i", 17: "stop-p", 18: "stop-b", 19: "stop-t", 20: "stop-d", 21: "stop-ck", 22: "stop-g", 23: "digraph-ch", 24: "short-o", 25: "short-a", 26: "short-e", 27: "short-u", 28: "short-oo", 29: "long-e", 30: "r-ar", 31: "cons-l", 32: "stop-j", 33: "r-or", 34: "r-er", 35: "long-oo",
       36: "schwa", 37: "long-a", 38: "long-i", 39: "long-o", 40: "ow-ou", 41: "oi-oy", 42: "r-ear", 43: "r-air", 44: "r-ure", 45: "extra-qu", 46: "extra-x", 1: "cons-m", 2: "cons-n", 3: "digraph-ng", 4: "cons-f", 5: "cons-v", 6: "digraph-th-quiet", 7: "digraph-th-voiced", 8: "cons-s", 9: "cons-z",
       10: "digraph-sh", 11: "digraph-zh", 12: "cons-h", 13: "cons-r", 14: "cons-w", 15: "cons-y"}
IPA = {"b": "stop-b", "d": "stop-d", "f": "cons-f", "h": "cons-h", "j": "cons-y", "k": "stop-ck", "m": "cons-m", "n": "cons-n", "p": "stop-p", "s": "cons-s", "t": "stop-t", "v": "cons-v", "w": "cons-w", "z": "cons-z", "ɡ": "stop-g", "dʒ": "stop-j", "tʃ": "digraph-ch", "ð": "digraph-th-voiced", "ŋ": "digraph-ng",
       "æ": "short-a", "ɛ": "short-e", "ɪ": "short-i", "ɑ": "short-o", "ə": "schwa", "ɝ": "r-er", "ɔ": "aw-au", "ɔɪ": "oi-oy", "aʊ": "ow-ou", "aɪ": "long-i", "eɪ": "long-a", "oʊ": "long-o", "i": "long-e", "u": "long-oo", "ɑɹ": "r-ar", "ɔɹ": "r-or", "ɛɹ": "r-air", "kw": "extra-qu", "ks": "extra-x"}
# (key, repo, path regex, mapper(stem)->sid or None, licence note)
def std(stem): return G.get(stem.lower().replace("-", "_") if stem.lower() not in ("oo-short",) else stem.lower())
SRC = [("rq", "Stevdak/readquest", r"public/audio/phonemes/", lambda s: {"oo_long": "long-oo", "oo_short": "short-oo"}.get(s) or std(s) if s not in ("ph", "ue", "ew", "u-e", "e-e", "ea", "wh") else None, "no licence stated"),
       ("pp", "TEHY0004/PhonicsPlayground", r"audio/phonemes/", lambda s: None if s in ("oo", "nk", "e", "u_e") and s != "e" else std(s), "no licence stated"),
       ("yr", "finereli/yarareads", r"content/sounds/recorded/eli/[^/]+$", lambda s: None if s in ("oo", "ue", "y_") else std(s), "repo MIT; audio terms not separately stated"),
       ("cc", "Outbackfencing1/charlottes-castle", r"public/sounds/", lambda s: None if s in ("oo", "ue", "ie") and s != "ie" else std(s), "no licence stated"),
       ("sq", "DanaHughes/sound-quest", r"audio/(?!chant)", lambda s: None if s in ("oo", "long_u") else std(s), "no licence stated"),
       ("rg", "rgoverthanam/Phonics", r"audio/sounds/sound-", lambda s: {"a-long": "long-a", "a-short": "short-a", "e-long": "long-e", "e-short": "short-e", "i-long": "long-i", "i-short": "short-i", "o-long": "long-o", "o-short": "short-o", "u-short": "short-u"}.get(s) or (std(s) if len(s) == 1 else None), "no licence stated"),
       ("hf", "hanabi3558/PhonicsFun", r"sounds/", lambda s: None if s in ("oo", "ea", "ey", "ew", "a", "o", "u", "i", "e") and False else (std(s) if s not in ("oo", "ea", "ew", "ey", "ue") else None), "no licence stated"),
       ("tp", "ThePhonemeLab/App", r"Audio/\d\d ", lambda s: TPL.get(int(s[:2])) if s[:2].isdigit() else None, "no licence stated"),
       ("s5", "s5s5/phonics", r"public/sound/", lambda s: IPA.get(s), "repo MIT; audio terms not separately stated; probably synthetic"),
       ("au", "liaminhawai-cmd/Phonics", r"recordings/au/phonemes/", lambda s: {"oo_long": "long-oo", "oo_short": "short-oo"}.get(s) or (std(s) if s != "yoo" else None), "no licence stated; AU voice"),
       ]
NEGSRC = [("bn", "brendanreid-droid/phonics-game", r"apps/game/assets/voice/human-au/ln\.", "no licence stated")]
def api(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "phonics-research"}), timeout=60))
man = []; negs = []
for key, repo, rx, mp, lic in SRC + [(k, r, x, None, l) for k, r, x, l in NEGSRC]:
    try: tree = api(f"https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1")["tree"]
    except Exception as e: print("tree fail", repo, e); continue
    files = [t["path"] for t in tree if t["type"] == "blob" and re.search(rx, t["path"]) and t["path"].lower().endswith((".mp3", ".m4a", ".wav", ".ogg")) and t.get("size", 0) < 1_500_000]
    for p in files:
        base = os.path.basename(p); stem = os.path.splitext(base)[0]
        if mp is None: sid = stem.split(".")[-1]; sid = {"a": "short-a", "f": "cons-f", "i": "short-i", "m": "cons-m", "p": "stop-p", "s": "cons-s", "t": "stop-t"}.get(sid)
        else:
            try: sid = mp(stem)
            except Exception: sid = None
        if not sid: continue
        voice = f"wh3_{key}" + (("_" + os.path.basename(os.path.dirname(p))) if key == "cc" else "")
        d = os.path.join(OUT, voice); os.makedirs(d, exist_ok=True); raw = os.path.join(d, "raw_" + re.sub(r"\W", "_", base)); wav = os.path.join(d, ("ln_" if mp is None else "") + f"{sid}__{re.sub(chr(92)+'W', '_', stem)}.wav")
        if not os.path.exists(wav):
            try: urllib.request.urlretrieve("https://raw.githubusercontent.com/%s/HEAD/%s" % (repo, urllib.parse.quote(p)), raw)
            except Exception as e: print("dl fail", p, e); continue
            r = subprocess.run([FF, "-y", "-loglevel", "error", "-i", raw, "-ac", "1", "-ar", "16000", wav], capture_output=True); os.remove(raw)
            if r.returncode: print("ffmpeg fail", p); continue
        (negs if mp is None else man).append(dict(path=wav, sid=sid, spk=voice, repo=repo, file=p, licence=lic, stem=stem))
json.dump(dict(pos=man, neg=negs), open(os.path.join(OUT, "manifest3.json"), "w"), indent=0)
c = collections.Counter(m["spk"] for m in man); print(dict(c), "neg", len(negs), "pos", len(man))
