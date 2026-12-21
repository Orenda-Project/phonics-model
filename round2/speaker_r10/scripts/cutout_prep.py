"""Gauntlet S (res/cutout) stage 1: every VCTK 0.92 p228 mic1 recording (CC BY 4.0) -> 22.05 kHz wav + espeak en-gb-x-rp phone units per word.
usage (.venv-piper): cutout_prep.py   -> res/cutout/src/*.wav, res/cutout/work/phones.jsonl. Reads the zip only."""
import os, re, json, zipfile, io
import soundfile as sf, librosa
from piper_tts.phonemize_espeak import EspeakPhonemizer
R = os.path.expanduser("~/kamal/phonics-model/round2"); C = R + "/speaker_r10/res/cutout"; SPK = "p228"
os.makedirs(C + "/src", exist_ok=True); os.makedirs(C + "/work", exist_ok=True)
z = zipfile.ZipFile(R + "/speaker_r10/data/vctk/VCTK-Corpus-0.92.zip")
UNITS = ["dʒ","tʃ","eɪ","aɪ","ɔɪ","aʊ","əʊ","ɪə","eə","ʊə","iː","uː","ɑː","ɔː","ɜː","ɛː","ɒː","æː"]; UNITS.sort(key=len, reverse=True)
PUNCT = set(",.?!;:\"()-"); ph = EspeakPhonemizer()
def units(chars):
    s = "".join(chars); res = []; i = 0; stress = 0
    while i < len(s):
        c = s[i]
        if c in "ˈˌ": stress = 1 if c == "ˈ" else 2; i += 1; continue
        if c in "ʲ˞": i += 1; continue
        for u in UNITS:
            if s.startswith(u, i): res.append(dict(u=u, st=stress)); stress = 0; i += len(u); break
        else: res.append(dict(u=c, st=stress)); stress = 0; i += 1
    return res
def phon_words(text):
    sents = ph.phonemize("en-gb-x-rp", text); words = []; cur = []; punct = ""; flat = []
    for s in sents: flat += s + [" "]
    for ch in flat:
        if ch == " ":
            if cur or punct: words.append((cur, punct)); cur = []; punct = ""
        elif ch in PUNCT: punct += ch
        else: cur.append(ch)
    return [(units(c), p) for c, p in words if c]
names = sorted(n for n in z.namelist() if f"/{SPK}/" in n and n.endswith("_mic1.flac")); n = 0
with open(C + "/work/phones.jsonl", "w") as fo:
    for nm in names:
        b = os.path.basename(nm).replace("_mic1.flac", "")
        try: tx = z.read(f"txt/{SPK}/{b}.txt").decode("utf8", "ignore").strip()
        except KeyError: continue
        ow = [re.sub(r"[^\w'’-]", "", w) for w in tx.split()]; ow = [w for w in ow if w]; pw = phon_words(tx); mode = "sentence"
        if len(pw) != len(ow):
            pw = [x for w in tx.split() for x in phon_words(w)]; mode = "perword"
            if len(pw) != len(ow): continue
        y, sr = sf.read(io.BytesIO(z.read(nm)), dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sf.write(f"{C}/src/{b}.wav", y, 22050, subtype="FLOAT")
        W = [dict(w=ow[i].lower(), units=pw[i][0], punct=pw[i][1]) for i in range(len(ow))]
        fo.write(json.dumps(dict(utt=b, speaker=SPK, text=tx, mode=mode, words=W), ensure_ascii=False) + "\n"); n += 1
print("utts", n, "of", len(names))
