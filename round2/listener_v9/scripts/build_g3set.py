"""Gate-3 big clean-phone test set (2026-12-20).  nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I build_g3set.py
Sources (all CORRECT-sound clips, never in any training list):
  T2H  = hil_test (29 held-out Hillenbrand speakers, 12 vowels) + t1c (2 held-out web speakers, 47 sounds): T2 clean rows.  NOT Chaski-derived.
  VAL  = cal_vc (VC variants of 6 VAL web speakers, 31 sounds): val speakers are not trained on but ARE the speakers used to calibrate thresholds -> reported separately.
Each CLEAN-candidate is phone-ised with the gate-3 fixed chain (300-3400 Hz, 8 kHz mu-law, 15 dB white noise, level 0.5, pad to 2 s) NDRAW times with deterministic per-clip seeds.
Labels: phonrec10 (wav2vec2-lv-60-espeak-cv-ft, same as phrec_ph.py) on the CLEAN SOURCE clip and on the phone-ised draw 0.
 consonant: CLEAN = target heard and no vowel after it; VOWEL = vowel after target; NOTARGET_*.   vowel sounds: VHEARD = a phone of the target vowel family heard; NOTARGET otherwise (no 'vowel after' test)."""
import os, sys, json, pickle, hashlib, numpy as np
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
R = KM + "/round2"; V9 = R + "/listener_v9"; sys.path.insert(0, V9 + "/scripts"); sys.dont_write_bytecode = True
import build_av as B
import torch, huggingface_hub
from transformers import AutoModelForCTC
torch.set_num_threads(4); NDRAW = 3; SH = int(sys.argv[1]); NSH = int(sys.argv[2])
SIDS = json.load(open(R + "/listener_v7/export/sids.json")); OUT = V9 + "/g3"; os.makedirs(OUT, exist_ok=True)
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hub_download(M, "vocab.json") if hasattr(huggingface_hub, "hub_download") else huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}; model = AutoModelForCTC.from_pretrained(M).eval()
def phones(y):
    y = np.concatenate([np.zeros(3200, "float32"), np.asarray(y, "float32"), np.zeros(3200, "float32")]); y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad(): ids = model(torch.from_numpy(y)[None]).logits[0].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): out.append(inv[i])
        prev = i
    return out
VOW = set("aeiouɐəɛɪʊɔɑæɜɨʌøyɒʉɚɤɯɵœ")
def isv(p): return any(c in VOW for c in p.replace("ː", "")) and not p.startswith(("j", "w"))
TG = {"stop-p": "p b", "stop-b": "p b", "stop-t": "t d ʈ ɖ", "stop-d": "t d ʈ ɖ", "stop-ck": "k ɡ g q", "stop-g": "k ɡ g q", "stop-j": "dʒ d͡ʒ ʤ tʃ ʒ", "digraph-ch": "tʃ t͡ʃ ʧ ʃ",
      "cons-w": "w ʋ", "cons-y": "j", "extra-qu": "k w", "extra-x": "k", "cons-f": "f v", "cons-s": "s z", "digraph-sh": "ʃ ɕ", "digraph-th-quiet": "θ f s", "cons-v": "v f",
      "cons-z": "z s", "digraph-th-voiced": "ð d z", "digraph-zh": "ʒ ʃ", "cons-h": "h ħ x", "cons-m": "m", "cons-n": "n ŋ", "digraph-ng": "ŋ n", "cons-l": "l ɫ", "cons-r": "ɹ r ɾ ɻ"}
TGV = {"short-a": "æ a ɐ ɑ", "short-e": "ɛ e", "short-i": "ɪ i ɨ", "short-o": "ɒ ɑ ɔ o", "short-u": "ʌ ɐ ə", "short-oo": "ʊ u ʉ", "long-a": "eɪ e ɛɪ ej", "long-e": "i ɪ", "long-i": "aɪ ai ɑɪ aj", "long-o": "oʊ əʊ o ɔ",
       "long-oo": "u ʉ ʊ", "aw-au": "ɔ ɒ ɑ", "oi-oy": "ɔɪ oɪ ɔj", "ow-ou": "aʊ ɑʊ au", "r-ar": "ɑ a ɐ", "r-or": "ɔ o ɒ", "r-er": "ɝ ɜ ɚ ə", "r-ear": "ɪə ɪɹ ɪ i", "r-air": "ɛə ɛɹ ɛ e", "schwa": "ə ɐ ɚ", "r-ure": "ʊə ʊɹ ʊ"}
def label(sound, ph):
    toks = ph.split(); anyv = any(isv(t) for t in toks)
    if sound in TGV:
        tg = TGV[sound].split(); return "VHEARD" if any(t.startswith(g) for t in toks for g in tg) else ("NOTARGET_VOWEL" if anyv else "NOTARGET_NOVOWEL")
    tg = TG[sound].split(); k = next((i for i, t in enumerate(toks) if any(t.startswith(g) for g in tg)), None)
    if k is None: return "NOTARGET_VOWEL" if anyv else "NOTARGET_NOVOWEL"
    return "VOWEL" if any(isv(t) for t in toks[k + 1:]) else "CLEAN"
T = V9 + "/t2"; t2 = pickle.load(open(T + "/t2_rows.pkl", "rb")); cal = pickle.load(open(T + "/cal_rows.pkl", "rb"))
def feat(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400
    e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); return nf, float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c))
src = [("T2H", r) for r in t2 if r["type"] == "pos" and r["cond"] == "clean" and r["stratum"] in ("hil_test", "t1c")] + [("VAL", r) for r in cal if r["type"] == "pos" and r["cond"] == "clean"]
rows = []; tsv = open(OUT + f"/G3_LABELS_part{SH}.tsv", "w"); tsv.write("gid\tpart\tstratum\tsrc_id\tspk\tsound\tsrc_phones\tsrc_label\tph_phones\tph_label\tmd5_draw0\n")
for gi, (part, r) in enumerate(src):
    if gi % NSH != SH: continue
    gid = f"g3_{gi:05d}"; sound = SIDS[r["ask"]]; assert sound in TG or sound in TGV, sound
    sp = " ".join(phones(r["wave"])); ws = []
    for d in range(NDRAW):
        rng = np.random.default_rng(int(hashlib.md5(f"{r['id']}|{d}".encode()).hexdigest()[:8], 16)); ws.append(B.phonise(r["wave"], rng, fixed=True, pad_to=2.0))
    pp = " ".join(phones(ws[0])); m0 = hashlib.md5(ws[0].tobytes() + str(r["ask"]).encode()).hexdigest()
    rows.append(dict(gid=gid, part=part, stratum=r["stratum"], src_id=r["id"], spk=r["spk"], ask=int(r["ask"]), sound=sound, src_label=label(sound, sp), ph_label=label(sound, pp), waves=ws, nf=[feat(w)[0] for w in ws], ro=[feat(w)[1] for w in ws], md5=m0, clean_wave=np.asarray(r["wave"], np.float32)))
    tsv.write("\t".join([gid, part, r["stratum"], r["id"], r["spk"], sound, sp, rows[-1]["src_label"], pp, rows[-1]["ph_label"], m0]) + "\n"); tsv.flush()
pickle.dump(rows, open(OUT + f"/g3_rows_part{SH}.pkl", "wb"))
import collections
print(len(rows), collections.Counter((r["part"], r["src_label"]) for r in rows))
