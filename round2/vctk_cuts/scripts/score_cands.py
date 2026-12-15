"""Stage 4: score candidate cuts with the frozen v6 verifier on CPU (a MACHINE score, not an ear).
usage: score_cands.py CANDS.jsonl CAND_WAVS_DIR OUT.jsonl [THREADS]   (sound-garden-listen venv)
Same prep as round2/speaker_r9/scripts/score6.py (16 kHz, peak 0.9, trim 40 dB, 50 ms margin)."""
import os, sys, json, numpy as np, torch, soundfile as sf, librosa
os.environ["HF_HUB_OFFLINE"] = "1"; torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 2)
R = os.path.expanduser("~/kamal/phonics-model"); EX = f"{R}/round2/listener_v6/export"
sys.path.insert(0, EX); sys.dont_write_bytecode = True
from scorer import load_scorer
m = load_scorer(f"{EX}/listener_v6.pt", None, "cpu"); sids = m.sids; thr = json.load(open(f"{EX}/thresholds.json"))["big_verifier"]
def prep(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    _, ix = librosa.effects.trim(y, top_db=40); mg = int(0.05 * 16000); return y[max(0, ix[0] - mg):ix[1] + mg]
done = set()
if os.path.exists(sys.argv[3]):
    for l in open(sys.argv[3]): done.add(json.loads(l)["cand"])
out = open(sys.argv[3], "a"); n = 0
with torch.inference_mode():
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r["cand"] in done: continue
        w = torch.tensor(prep(f"{sys.argv[2]}/{r['cand']}"))[None]; k = torch.tensor([sids.index(r["sound"])])
        lp = m(w).exp()[0].numpy(); ver = float(m.verify(w, k)[0]); t = int(np.argmax(lp[:47]))
        out.write(json.dumps({"cand": r["cand"], "v6_p": round(float(lp[sids.index(r["sound"])]), 4), "v6_top1": sids[t], "v6_top1_p": round(float(lp[t]), 4), "v6_ver": round(ver, 4), "v6_ok": ver >= thr["0.1"], "v6_ok5": ver >= thr["0.05"]}) + "\n"); n += 1
        if n % 50 == 0: out.flush(); print(n, flush=True)
print("scored", n)
