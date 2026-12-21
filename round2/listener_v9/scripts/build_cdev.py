"""CLEAN DEV pool (12-21): the validation side for a clean listener's thresholds and checkpoint choice. Rows in the pairs7 / T2 format (score_t2.py NAME onnx FILE cdev).
Only allow-listed audio: the 10 VCTK DEV speakers of round2/clean_allowlist.json (adult, CC BY 4.0; in no training list, not in T2). No child rows, no Chaski, no Hillenbrand, no web clips.
  positives  approved cut-outs of the dev speakers (+ machine-passed unapproved cuts for sounds with < 20 approved, tag 'pl:')
  negatives  NEAR x3, RAND x2, ART, AV (consonant + lengthened dev-speaker vowel tail), LN (synthetic letter names from dev-speaker cuts); every row as a clean copy AND a phone-degraded copy (phonechain, as pairs7)
Writes listener_v9/clean/cdev_rows.pkl + CDEV_MANIFEST.tsv (md5 per row).   CUDA_VISIBLE_DEVICES= python -I build_cdev.py"""
import os, sys, json, pickle, hashlib, collections, numpy as np, torch
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "listener_v7", "scripts")); sys.path.insert(0, HERE)
from lib6 import *
import evalsets, phonechain
from evalsets import NEAR_KEYS
from augment import tempo
import ds_clean as DC, allowlist as AL
OUT = os.path.join(R2, "listener_v9", "clean"); os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(1221); G = torch.Generator(); G.manual_seed(1221)
ap_ = DC.approved("dev"); un = DC.cuts("dev"); AL.guard_split(ap_ + un, "dev", "build_cdev")
cnt = collections.Counter(r["sid"] for r in ap_); pos = [dict(r, tag="ap:" + r["id"]) for r in ap_]; byu = collections.defaultdict(list)
for r in un: byu[r["sid"]].append(r)
for s in SIDS:
    need = 20 - cnt.get(s, 0)
    if need > 0 and byu[s]:
        for k in rng.permutation(len(byu[s]))[:need]: pos.append(dict(byu[s][int(k)], tag="pl:" + byu[s][int(k)]["id"]))
tails = [r for r in ap_ + un if r["sid"] in DC.TAILS]; rows = []
def degr(x): x = np.asarray(x, np.float32); t = torch.from_numpy(x)[None]; return phonechain.degrade(t, torch.zeros(1, dtype=torch.long), torch.full((1,), len(x)), G)[0].numpy().astype(np.float32)
def feat(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400
    if n < 3: return 0.0, 4000.0
    e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); ro = float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c)); return nf, ro
def add(cond, typ, wave, ask, correct, spk, accept, tag):
    nf, ro = feat(wave); rows.append(dict(stratum="cdev", set="val", cond=cond, type=typ, wave=np.asarray(wave, np.float32), ask=int(ask), correct=bool(correct), spk="vctk_" + AL.vspk(spk), src="vctk_dev", accept=list(accept), nf=nf, ro=ro, tag=tag))
def partner(a):
    sid = SIDS[a]
    while True:
        p = S2I[NEAR_KEYS[sid][int(rng.integers(len(NEAR_KEYS[sid])))]] if rng.random() < 0.85 else int(rng.integers(47))
        if p != a: return p
def tail():
    w = load16(tails[int(rng.integers(len(tails)))]["path"]); return tempo(w, 1.0 / rng.uniform(1.3, 3.0)) if len(w) >= 2048 else np.tile(w, 2)
for r in pos:
    x = prep(load16(r["path"])); a = S2I[r["sid"]]; fam = [("pos", x, a, True)] + [("NEAR", x, partner(a), False) for _ in range(3)]
    for _ in range(2):
        p = int(rng.integers(47))
        while p == a: p = int(rng.integers(47))
        fam.append(("RAND", x, p, False))
    k = list(ARTS)[int(rng.integers(len(ARTS)))]; fam.append(("ART", artefact(x, k, rng), a, False))
    if r["sid"] in CONSONANT: fam.append(("AV", added_vowel(x, tail(), rng), a, False))
    for typ, w, ask, cor in fam:
        for cond in ("clean", "phone"): add(cond, typ, degr(w) if cond == "phone" else w, ask, cor, r["spk"], [a], r["tag"])
# synthetic letter names, per dev speaker where the speaker has every needed sound (else any dev speaker)
by = collections.defaultdict(list)
for r in ap_ + un: by[r["sid"]].append(r)
for sid, seq in DC.LETTERS.items():
    if sid not in S2I or not all(by[q] for q in seq): continue
    for j in range(8):
        parts = []; spk = None
        for q in seq:
            c = by[q][int(rng.integers(len(by[q])))]; spk = spk or c["spk"]; x = load16(c["path"]); x = x / (rms(x) + 1e-9)
            if q not in CONSONANT and len(x) >= 2048: x = tempo(x, 1.0 / rng.uniform(1.2, 2.5))
            parts.append(fade6(x.astype(np.float32), 160))
        w = np.concatenate(parts); w = prep(w / (np.abs(w).max() + 1e-9) * 0.9)
        for cond in ("clean", "phone"): add(cond, "LN", degr(w) if cond == "phone" else w, S2I[sid], False, spk, [S2I[sid]], f"ln:{sid}:{j}")
for k, r in enumerate(rows): r["id"] = f"cdev_{k:05d}"; r["md5"] = hashlib.md5(r["wave"].tobytes() + str(r["ask"]).encode()).hexdigest()
assert {AL.vspk(r["spk"]) for r in rows} <= AL.DEV
pickle.dump(rows, open(OUT + "/cdev_rows.pkl", "wb"))
with open(OUT + "/CDEV_MANIFEST.tsv", "w") as f:
    f.write("id\tcond\ttype\task\tcorrect\tspk\ttag\tmd5\n")
    for r in rows: f.write("\t".join(map(str, [r["id"], r["cond"], r["type"], SIDS[r["ask"]], int(r["correct"]), r["spk"], r["tag"], r["md5"]])) + "\n")
meta = {k: np.array([r[k] for r in rows]) for k in ("set", "cond", "type", "ask", "correct", "spk", "nf", "ro", "stratum", "src")}; meta["n"] = len(rows); pickle.dump(meta, open(OUT + "/cdev_meta.pkl", "wb"))
print(len(rows), "rows;", sum(r["type"] == "pos" for r in rows), "positives;", len({r["spk"] for r in rows}), "speakers;", len({r["ask"] for r in rows if r["type"] == "pos"}), "sounds;", dict(collections.Counter(r["type"] for r in rows)))
