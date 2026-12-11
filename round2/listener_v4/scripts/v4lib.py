"""listener v4 shared helpers: sound ids, phone maps, int16 segment packs, speaker-hash splits."""
import os, json, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
R2 = os.path.dirname(V4)
SIDS = json.load(open(os.path.join(R2, "listener", "sids.json"))) if os.path.exists(os.path.join(R2, "listener", "sids.json")) else json.load(open(os.path.join(HERE, "sids.json")))
S2I = {s: i for i, s in enumerate(SIDS)}
NEG = 47
SR = 16000

# ARPAbet (speechocean762, stress digits stripped, AH0 = schwa) -> sound id
ARPA = {"P": "stop-p", "B": "stop-b", "T": "stop-t", "D": "stop-d", "K": "stop-ck", "G": "stop-g", "JH": "stop-j", "CH": "digraph-ch",
        "W": "cons-w", "Y": "cons-y", "F": "cons-f", "S": "cons-s", "SH": "digraph-sh", "TH": "digraph-th-quiet", "V": "cons-v", "Z": "cons-z",
        "DH": "digraph-th-voiced", "ZH": "digraph-zh", "HH": "cons-h", "M": "cons-m", "N": "cons-n", "NG": "digraph-ng", "L": "cons-l", "R": "cons-r",
        "AE": "short-a", "EH": "short-e", "IH": "short-i", "AA": "short-o", "AH": "short-u", "UH": "short-oo", "EY": "long-a", "IY": "long-e",
        "AY": "long-i", "OW": "long-o", "UW": "long-oo", "AO": "aw-au", "OY": "oi-oy", "AW": "ow-ou", "ER": "r-er"}
ARPA_SEQ = {("AA", "R"): "r-ar", ("AO", "R"): "r-or", ("IH", "R"): "r-ear", ("IY", "R"): "r-ear", ("EH", "R"): "r-air", ("UH", "R"): "r-ure",
            ("K", "W"): "extra-qu", ("K", "S"): "extra-x"}
# Common Phone English IPA (British-style MFA) -> sound id. o: (long) 'ɔː' is aw-au (r-or is the same vowel in non-rhotic speech; r-or gets its data elsewhere)
IPA = {"p": "stop-p", "b": "stop-b", "t": "stop-t", "d": "stop-d", "k": "stop-ck", "ɡ": "stop-g", "g": "stop-g", "dʒ": "stop-j", "tʃ": "digraph-ch",
       "w": "cons-w", "j": "cons-y", "f": "cons-f", "s": "cons-s", "ʃ": "digraph-sh", "θ": "digraph-th-quiet", "v": "cons-v", "z": "cons-z",
       "ð": "digraph-th-voiced", "ʒ": "digraph-zh", "h": "cons-h", "m": "cons-m", "n": "cons-n", "ŋ": "digraph-ng", "l": "cons-l", "r": "cons-r",
       "æ": "short-a", "e": "short-e", "ɪ": "short-i", "ɒ": "short-o", "ʌ": "short-u", "ʊ": "short-oo", "ə": "schwa", "eɪ": "long-a", "iː": "long-e",
       "aɪ": "long-i", "əʊ": "long-o", "uː": "long-oo", "ɔː": "aw-au", "ɔɪ": "oi-oy", "aʊ": "ow-ou", "ɑː": "r-ar", "ɜː": "r-er", "ɪə": "r-ear",
       "eə": "r-air", "ʊə": "r-ure"}
IPA_SEQ = {("k", "w"): "extra-qu", ("k", "s"): "extra-x"}

def spk_split(spk, fr=(0.80, 0.06), salt="v4"):
    """speaker-level split by hash: train / val / test (rest)."""
    h = int(hashlib.md5((salt + spk).encode()).hexdigest(), 16) % 10000 / 10000.0
    return "train" if h < fr[0] else ("val" if h < fr[0] + fr[1] else "test")

class PackWriter:
    def __init__(self, path):
        self.path, self.chunks, self.off, self.f = path, [], 0, open(path + ".idx.jsonl", "w")
    def add(self, a, **meta):
        q = np.clip(a * 32768, -32768, 32767).astype(np.int16)
        self.f.write(json.dumps(dict(off=self.off, n=len(q), **meta)) + "\n"); self.chunks.append(q); self.off += len(q)
    def close(self):
        self.f.close(); np.save(self.path + ".npy", np.concatenate(self.chunks))

class Pack:
    def __init__(self, path):
        self.arr = np.load(path + ".npy", mmap_mode="r")
        self.idx = [json.loads(l) for l in open(path + ".idx.jsonl")]
    def get(self, i):
        r = self.idx[i]
        return np.asarray(self.arr[r["off"]:r["off"] + r["n"]], dtype=np.float32) / 32768.0
