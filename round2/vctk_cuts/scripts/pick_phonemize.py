"""Stage 1 (venv-piper): choose speakers/utterances, read VCTK text from the zip (read only), phonemize with espeak en-gb-x-rp.
usage: pick_phonemize.py OUT.jsonl NSPK NUTT_PER_SPK   -> one json per utterance: words with phone units, stress, punctuation."""
import sys, os, re, json, zipfile, collections, random
from piper_tts.phonemize_espeak import EspeakPhonemizer
R = os.path.expanduser("~/kamal/phonics-model/round2"); D = R + "/speaker_r10/data"
out, NSPK, NUTT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
z = zipfile.ZipFile(D + "/vctk/VCTK-Corpus-0.92.zip")
info = {}
for l in z.read("speaker-info.txt").decode().splitlines()[1:]:
    p = l.split()
    if len(p) >= 4: info[p[0]] = dict(age=p[1], gender=p[2], accent=p[3], region=" ".join(p[4:]))
rows = collections.defaultdict(list)
for l in open(D + "/mix/metadata_vctk.csv"):
    f, s, _ = l.rstrip("\n").split("|"); rows[s.replace("vctk_", "")].append(f)
# round-robin over (gender, accent) groups so female/male and accents stay balanced
groups = collections.defaultdict(list)
for s in sorted(rows): groups[(info[s]["gender"], info[s]["accent"])].append(s)
order = []; keys = sorted(groups, key=lambda k: (k[1], k[0]))
# alternate gender within accent rotation
i = 0
while any(groups.values()):
    for k in keys:
        if groups[k]: order.append(groups[k].pop(0))
chosen = []
gcount = {"F": 0, "M": 0}
for s in order:
    g = info[s]["gender"]
    if len(chosen) >= NSPK: break
    if gcount[g] >= (NSPK + 1) // 2: continue
    chosen.append(s); gcount[g] += 1
print("speakers", len(chosen), gcount, collections.Counter(info[s]["accent"] for s in chosen), flush=True)
UNITS = ["dʒ","tʃ","eɪ","aɪ","ɔɪ","aʊ","əʊ","ɪə","eə","ʊə","iː","uː","ɑː","ɔː","ɜː","ɛː","ɒː","æː"]
UNITS.sort(key=len, reverse=True)
PUNCT = set(",.?!;:\"()-")
ph = EspeakPhonemizer()
def units(chars):
    s = "".join(chars); res = []; i = 0; stress = 0
    while i < len(s):
        c = s[i]
        if c in "ˈˌ": stress = 1 if c == "ˈ" else 2; i += 1; continue
        if c in "ʲ˞": i += 1; continue
        for u in UNITS:
            if s.startswith(u, i): res.append(dict(u=u, st=stress)); stress = 0; i += len(u); break
        else:
            res.append(dict(u=c, st=stress)); stress = 0; i += 1
    return res
def phon_words(text):
    sents = ph.phonemize("en-gb-x-rp", text); words = []; cur = []; punct = ""
    flat = []
    for s in sents: flat += s + [" "]
    for ch in flat:
        if ch == " ":
            if cur or punct:
                words.append((cur, punct)); cur = []; punct = ""
        elif ch in PUNCT: punct += ch
        else: cur.append(ch)
    return [(units(c), p) for c, p in words if c]
res = []
for s in chosen:
    fs = sorted(rows[s]); random.Random(s).shuffle(fs)
    n = 0
    for f in fs:
        if n >= NUTT: break
        b = f[:-4]
        try: tx = z.read(f"txt/{s}/{b}.txt").decode("utf8", "ignore").strip()
        except KeyError: continue
        ow = [re.sub(r"[^\w'’-]", "", w) for w in tx.split()]; ow = [w for w in ow if w]
        pw = phon_words(tx)
        if len(pw) != len(ow):  # fall back to one word at a time (weak forms are lost, flagged)
            pw = [x for w in tx.split() for x in phon_words(w)]; mode = "perword"
            if len(pw) != len(ow): continue
        else: mode = "sentence"
        W = [dict(w=ow[i].lower(), units=pw[i][0], punct=pw[i][1]) for i in range(len(ow))]
        res.append(dict(utt=b, speaker=s, gender=info[s]["gender"], accent=info[s]["accent"], text=tx, mode=mode, words=W)); n += 1
with open(out, "w") as fo:
    for r in res: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("utts", len(res), "perword", sum(r["mode"] == "perword" for r in res), flush=True)
