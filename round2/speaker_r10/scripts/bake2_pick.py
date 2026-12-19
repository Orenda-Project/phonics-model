"""Pick the best take per sound from the wide search and render it. usage: bake2_pick.py SCENARIO [--models A,B] [--voices v1,v2] [--trimmed]
Rule (consonants): target phone heard AND no vowel heard AND teacher v6 >= 0.38, highest v6; if none, relax in this order: (target, no vowel), (target, v6>=.38), (v6).
Stops/vowels: target heard, then highest v6 (stops are left alone; their vowel flag is reported only). Output res/bake2/<SCENARIO>/{<sid>.wav, selection.json}.
--trimmed also reads res/bake2/trim/trimmed.jsonl (trimmed variants made by bake2_trim.py) as extra candidates."""
import sys, os, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake2_lib import *
import soundfile as sf
def key(r):
    if r["sid"] in HOLD or r["sid"] in ("extra-qu",): return (r["target"] and not r["vowel"] and r["v6"] >= .38, r["target"] and not r["vowel"], r["target"] and r["v6"] >= .38, r["v6"])
    return (r["target"], r["v6"] >= .38, r["v6"])
def load(models=None, voices=None, trimmed=False):
    rows = []
    for f in sorted(glob.glob(f"{S}/res/bake2/search/*.jsonl")) + (glob.glob(f"{S}/res/bake2/trim/trimmed.jsonl") if trimmed else []):
        for l in open(f):
            r = json.loads(l)
            if (models and r["model"] not in models) or (voices and r["voice"] not in voices): continue
            rows.append(r)
    return rows
def pick(rows):
    by = collections.defaultdict(list)
    for r in rows: by[r["sid"]].append(r)
    return {sid: max(L, key=key) for sid, L in by.items()}
def render_row(r, cache={}):
    k = (r["model"], r["voice"])
    if k not in cache: cache[k] = Synth(f"{S}/exports/{r['model']}_fixnoise.onnx", r["voice"])
    y = cache[k].render(r["sid"], r["T"], r["ns"], r["nw"], r["seed"])
    if r.get("cut") is not None: y = apply_cut(y, r["cut"]); 
    return y
def apply_cut(y, cut_s, fade_ms=15):
    n = int(cut_s * 22050); y = y[:n].copy(); f = int(fade_ms / 1000 * 22050); f = min(f, len(y))
    y[-f:] *= np.linspace(1, 0, f, dtype=np.float32) ** 1; return y / (np.abs(y).max() + 1e-9) * 0.9
if __name__ == "__main__":
    sc = sys.argv[1]; a = sys.argv[2:]; models = a[a.index("--models") + 1].split(",") if "--models" in a else None; voices = a[a.index("--voices") + 1].split(",") if "--voices" in a else None
    rows = load(models, voices, "--trimmed" in a); sel = pick(rows); OUT = f"{S}/res/bake2/{sc}"; os.makedirs(OUT, exist_ok=True)
    for sid, r in sel.items(): sf.write(f"{OUT}/{sid}.wav", render_row(r), 22050, subtype="PCM_16")
    json.dump(sel, open(f"{OUT}/selection.json", "w"), indent=1, ensure_ascii=False)
    c = [s for s in HOLD if sid in sel] if False else HOLD
    print(sc, "sounds", len(sel), "| hold sounds with a clean take (target, no vowel):", sum(sel[s]["target"] and not sel[s]["vowel"] for s in HOLD if s in sel), "/17 | mean v6", round(sum(r["v6"] for r in sel.values()) / len(sel), 3))
