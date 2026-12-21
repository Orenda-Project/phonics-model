"""Frozen blind table for the harsh critic (separate sub-agent). For every sound: X / Y = NEW and LIVE in random order (seeded), with measures only:
UTMOS, spectral flux, periodicity, F0 instability, composite NAT, held-out tail vowel (xlsr, timit; vt = max vowel mass in the last 35% of the voiced span), phone recogniser string (lv-60), tf5 p,
and cosine similarity of the posterior feature vector to the mean of the human clips of that sound. usage: bake5_judgetable.py [round]. Writes res/bake5/judge/table_<round>.json (blind) and key_<round>.json (labels; the judge never reads it)."""
import sys, os, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake5_lib import *
import bake4_lib as b4
from bake5_select import nat
os.environ["HF_HOME"] = b4.B4 + "/hf"
rnd = sys.argv[1] if len(sys.argv) > 1 else "r1"; os.makedirs(f"{B5}/judge", exist_ok=True)
ref = json.load(open(f"{B5}/scored_ref.json")); LR = json.load(open(f"{B5}/live_ref.json")); sel = json.load(open(f"{B5}/sel.json")); fin = json.load(open(f"{B5}/final_p228/best_clean.json"))
sc = {json.loads(l)["id"]: json.loads(l) for l in open(f"{B5}/scored.jsonl")}
pool = {}
for f in glob.glob(f"{B5}/pool/*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("pass"): pool[r["id"]] = r
J = b4.Judge(); man = json.load(open(f"{B3}/bar/manifest.json")); HV = {}
for s in man["sounds"]:
    vs = [b4.vec(J, *b4.load_wav(f"{B3}/bar/{f}"))[0] for f in [r["file"] for r in s["rumi"] if not r["synthetic"]] + [d["file"] for d in s["dataset"]]]
    if vs: HV[s["sid"]] = np.mean(vs, 0)
def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
def rd(x): return None if x is None else round(float(x), 3)
def meas(y, sr, s, r):
    v = b4.vec(J, y, sr)[0]; sid = s["sid"]
    return {"utmos": rd(s.get("mos")), "flux": rd(s.get("flux")), "periodicity": rd(s.get("per")), "f0_instability": rd(s.get("f0cv")), "naturalness_composite": round(nat(s), 3), "tail_vowel_xlsr": rd(s.get("vt_x")), "tail_vowel_timit": rd(s.get("vt_t")),
            "phones_lv60": r.get("phones"), "teacher_p": r.get("t5"), "human_similarity": round(cos(v, HV[sid]), 3) if sid in HV else None, "dur_s": round(len(y) / sr, 3)}
rows, key = [], {}; R_ = random.Random(7)
for sid in sel:
    n = pool[sel[sid]["new"]]; sn = sc[sel[sid]["new"]]; yn, sr = load(f"{B5}/pool/{n['wav']}"); yl, sr2 = load(f"{LIVE}/best_clean/{sid}.wav")
    mn = meas(yn, sr, {**sn, "sid": sid}, n); ml = meas(yl, sr2, {**ref["live"][sid], "sid": sid}, LR[sid])
    flip = R_.random() < 0.5; X, Y = (ml, mn) if flip else (mn, ml); key[sid] = {"X": "live" if flip else "new", "Y": "new" if flip else "live"}
    rows.append({"sound": sid, "X": X, "Y": Y})
json.dump({"round": rnd, "note": "X and Y are randomly NEW or LIVE. Higher is better for utmos, flux, periodicity, naturalness_composite, human_similarity; lower is better for f0_instability, tail_vowel_*. Sound is a held or glide consonant if it is cons-*/stop-*/digraph-*/extra-*, else a vowel (vowels have vowels by design).", "rows": rows}, open(f"{B5}/judge/table_{rnd}.json", "w"), indent=1)
json.dump(key, open(f"{B5}/judge/key_{rnd}.json", "w"), indent=1); print("table", len(rows))
