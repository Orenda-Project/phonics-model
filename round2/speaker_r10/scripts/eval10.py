"""Synthesize the 47 isolated sounds (flag 'alone') and 20 words/blends (flag 'word') from a Piper ONNX (multi-speaker) and write clips + jsonl for score6.py.
usage: eval10.py ONNX OUTDIR SPEAKER [--stops-schwa] ; venv-piper, CPU.
Duration (item 6): noise_w=0 makes durations deterministic, so length_scale is set per sound in two passes to land on the class target (fricatives/nasals/liquids 0.6 s, voiced fricatives 0.7, vowels 0.6, stops 0.35, with schwa 0.45).
Noise (item 5): unvoiced fricatives noise_scale 0.8, others 0.3; per-class, never lowered globally."""
import sys, os, json, csv, numpy as np, onnxruntime as ort, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); ONNX, OUT, SPK = sys.argv[1:4]; SCH = "--stops-schwa" in sys.argv
OUT = os.path.abspath(OUT); os.makedirs(OUT, exist_ok=True)
FOLD = bool(os.environ.get("FOLDED")); cfg = json.load(open(os.environ.get("CFG", ONNX + ".json"))); sidmap = cfg.get("speaker_id_map", {}); spk = sidmap[SPK] if SPK in sidmap else (0 if FOLD else int(SPK))
ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
pm = json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json"))["phoneme_id_map"]; SCHWA = pm["ə"][0]
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
def syn(i, ns, ls, nw, seed=int(os.environ.get("SEED", "0"))):
    np.random.seed(seed)
    return sess.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32), **({} if FOLD else {"sid": np.array([spk], dtype=np.int64)})})[0].squeeze().astype(np.float32)
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"}; STOP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
STOPD = float(os.environ.get("STOPDUR", "0.12"))
def tgt(sid): return (STOPD + (0.1 if SCH else 0)) if sid in STOP else 0.7 if inv[sid]["class"] == "voiced_fricative" else 0.6
def dur(y): 
    e = np.abs(y) > 0.02 * np.abs(y).max() if len(y) else y; ix = np.where(e)[0]; return (ix[-1] - ix[0]) / 22050 if len(ix) else 0
SET = json.load(open(os.environ["SETTINGS"])) if os.environ.get("SETTINGS") else {}
rows = []
for sid, base in ids.items():
    b = list(base)
    if SCH and sid in STOP: b = b[:-1] + [SCHWA, 0, 2]
    i = b[:2] + [int(os.environ.get("FLAG", "250")), 0] + b[2:]
    if os.path.basename(ONNX).startswith(('S', 'T')): i = [1, 0, 170 + sorted(ids).index(sid), 0, 2]  # variant S: dedicated symbol per isolated sound
    ns = 0.8 if sid in UNV else 0.3; nw = 0.0; T = tgt(sid)
    if sid in SET: ns, nw, T = SET[sid]["ns"], SET[sid]["nw"], SET[sid]["dur"]
    y = syn(i, ns, 1.0, nw); d0 = max(dur(y), 0.05); ls = float(np.clip(T / d0, 0.2, 8.0)); y = syn(i, ns, ls, nw)
    p = f"{OUT}/{sid}.wav"; sf.write(p, y / (np.abs(y).max() + 1e-9) * 0.9, 22050, subtype="PCM_16"); rows.append({"row": sid, "sid": sid, "path": p, "ls": ls, "dur": dur(y)})
open(f"{OUT}/clips.jsonl", "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
WORDS = "sa at sat ship thin van zip ring leg pig fish sun chin zoo hat vet log wet red pen".split()
from piper_tts.phonemize_espeak import EspeakPhonemizer
from piper_tts.phoneme_ids import phonemes_to_ids
ph = EspeakPhonemizer(); os.makedirs(f"{OUT}/words", exist_ok=True)
for w in WORDS:
    flat = [c for s in ph.phonemize("en-gb-x-rp", w) for c in s]; i = phonemes_to_ids(flat, pm); i = i[:2] + [251, 0] + i[2:]
    y = syn(i, 0.667, 1.0, 0.3); sf.write(f"{OUT}/words/{w}.wav", y / (np.abs(y).max() + 1e-9) * 0.9, 22050, subtype="PCM_16")
print("done", len(rows), "sounds", len(WORDS), "words", flush=True)
