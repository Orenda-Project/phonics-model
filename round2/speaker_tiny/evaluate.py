"""Machine scoring of one (acoustic, vocoder) pair.  python evaluate.py --ac ck/ac_r1.pt --voc ck/voc_ft.pt --tag r1
Sets: take (held-out takes of seen sound+voice pairs; real voices and Alice-converted), pair (sound+voice pair never seen together),
val (47 real clips of a voice never in training; synthesized with Alice and with a real teacher voice), len (lengths never seen: 0.6x and 1.5x).
Per clip: DTW mel-cepstral distortion (on log-mel DCT 1..13, so approximate), multi-res STFT distance, gate measures,
HNR and noise floor. Listener = round-1 critic v2 (frozen, copy in critic/)."""
import argparse, os, sys, json, pickle, collections, numpy as np, torch, soundfile as sf, scipy.fft, librosa
os.environ.setdefault("HF_HOME", os.path.expanduser("~/kamal/phonics-model/round1/critic_v2/hf_home")); os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/eval")); sys.path.insert(0, "critic")
import gates
from common import *
from acoustic import Acoustic
ap = argparse.ArgumentParser(); ap.add_argument("--ac", required=True); ap.add_argument("--voc", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--data", default="data/items3.pkl"); ap.add_argument("--no_listener", action="store_true"); ap.add_argument("--no_piper", action="store_true"); a = ap.parse_args()
dev = "cuda"; P = os.path.expanduser("~/kamal/phonics-model")
d = pickle.load(open(a.data, "rb")); items, sids = d["items"], d["sids"]
ck = torch.load(a.ac, map_location=dev); voices, methods = ck["voices"], ck["methods"]
SID = {s: i for i, s in enumerate(sids)}; VID = {v: i for i, v in enumerate(voices)}; MID = {m: i for i, m in enumerate(methods)}
F0 = ck.get("f0", False)
am = Acoustic(len(sids), len(voices), len(methods), ck["D"], ck["I"], f0=F0, glide=ck.get("glide", False)).to(dev); am.load_state_dict(ck["model"]); am.eval()
if F0:
    from vocf0 import VocoderF0; voc = VocoderF0(harm=torch.load(a.voc, map_location="cpu").get("harm", False)).to(dev)
else: voc = Vocoder().to(dev)
voc.load_state_dict(torch.load(a.voc, map_location=dev)["voc"]); voc.eval()
MU, SD = ck["MU"], ck["SD"]
out = f"out/{a.tag}"; os.makedirs(out, exist_ok=True)
cls = {s: gates.sound_class(s) for s in sids}
FRICSET = {"cons-s", "digraph-sh", "cons-f", "digraph-th-quiet"}
GLIDE = {"oi-oy", "ow-ou", "long-a", "long-i", "long-o", "r-ear", "r-air", "r-ure"}
VOICED = gates.VOICED_CONT | {"cons-v", "cons-z"} | {s for s in sids if cls[s] == "vowel"}


@torch.no_grad()
def synth(sid, voice, meth, nfr):
    m, _ = am(torch.tensor([[SID[sid]]], device=dev), torch.tensor([[nfr]], device=dev), torch.tensor([VID[voice]], device=dev), torch.tensor([MID[meth]], device=dev))
    if F0:
        v = (m[:, NMEL + 1] > 0.5).float(); w = voc(m[:, :NMEL] * SD + MU, torch.stack([m[:, NMEL] * v, v], 1))
    else: w = voc(m * SD + MU)
    return fit(w, (nfr - 1) * HOP)[0].cpu().numpy()


def nfr_of(y): return 1 + len(pad256(y)) // HOP
_mfe = MelFE()
def mc(y):
    m = _mfe(torch.tensor(pad256(y).astype(np.float32))[None])[0].numpy()
    return scipy.fft.dct(m, axis=0, norm="ortho")[1:14]
def mcd(a_, b_):
    A, B = mc(a_), mc(b_)
    _, wp = librosa.sequence.dtw(A, B, metric="euclidean")
    dd = np.array([np.sum((A[:, i] - B[:, j]) ** 2) for i, j in wp])
    return float((10 / np.log(10)) * np.sqrt(2 * dd).mean())
def mrs(a_, b_):
    n = min(len(a_), len(b_)); A = torch.tensor(a_[:n])[None]; B = torch.tensor(b_[:n])[None]
    return float(mr_stft(A, B))
def meas(y, sid):
    y = np.pad(y, (0, max(0, 2048 - len(y)))); m = gates.measure(y); r = {"dur": m["dur"], "voiced": m["voiced_frac"], "hnr": (float(np.clip(m["hnr"], -10, 40)) if not np.isnan(m["hnr"]) else None), "tail_voiced": m["tail_voiced"],
        "floor_db": float(np.percentile(m["env"], 10) - m["env"].max()), "rms_db": m["rms_db"], "lead": m["t0"]}
    if sid in ("cons-s", "digraph-sh", "cons-f", "digraph-th-quiet"):
        f, Pw = gates.spectrum(m["seg"]); r["cog"] = float((f * Pw).sum() / (Pw.sum() + 1e-12))
    if sid in FRICSET or sid in ("digraph-ch", "stop-j", "cons-h"):
        f, Pw = gates.spectrum(m["seg"]); r["cog"] = float((f * Pw).sum() / (Pw.sum() + 1e-12)); r["hf4"] = float(Pw[f > 4000].sum() / (Pw.sum() + 1e-12))
    if cls[sid] == "vowel" or sid in GLIDE:
        try:
            import parselmouth
            snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR); fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
            t0, t1 = m["t0"], m["t1"]; tr = []
            for q in (0.2, 0.5, 0.8):
                tt = t0 + q * (t1 - t0); tr.append((fm.get_value_at_time(1, tt), fm.get_value_at_time(2, tt)))
            r["formants"] = [[None if np.isnan(v) else float(v) for v in x] for x in tr]
        except Exception: pass
    if cls[sid] in ("stop", "stop_like", "combo"):
        r["burst"] = float((m["env"][4:] - m["env"][:-4]).max())
    return r

rows = []
def add(setname, name, sid, voice, y, ref=None, refname=None):
    p = f"{out}/{setname}__{name}.wav"; sf.write(p, y, SR)
    r = {"set": setname, "name": name, "sid": sid, "voice": voice, "path": os.path.abspath(p), "m": meas(y, sid)}
    if ref is not None:
        r["mcd"] = mcd(y, ref); r["mrs"] = mrs(y, ref); r["ref"] = refname
    rows.append(r)

real_by = collections.defaultdict(list)
for it in items:
    if it["kind"] == "real" and it["split"] in ("train", "take", "pair"): real_by[(it["sid"], it["voice"])].append(it)
# ---- floor: distance between two real takes of the same sound and voice
floor = []
for k, v in real_by.items():
    if len(v) >= 2: floor.append({"mcd": mcd(v[0]["wav"], v[1]["wav"]), "mrs": mrs(v[0]["wav"], v[1]["wav"])})
# ---- sets
for it in items:
    sp = it["split"]
    if sp in ("take", "pair", "take_conv", "pair_conv"):
        if it["voice"] not in VID: continue
        meth = it["method"]; y = synth(it["sid"], it["voice"], meth, nfr_of(it["wav"]))
        if sp == "pair_conv" and it["voice"].startswith("v"): sp = "pair_v"
        add(sp, it["id"].replace("/", "_"), it["sid"], it["voice"], y, it["wav"], it["id"])
        sf.write(f"{out}/REF_{sp}__{it['id'].replace('/', '_')}.wav", it["wav"], SR)
for it in items:
    if it["split"] == "val":
        for v, m_ in tuple((v_, m_) for v_, m_ in (("alice", "seedvc"), ("v01", "seedvc"), ("v08", "seedvc"), ("v03", "seedvc"), ("emma", "cosyvoice_vc"), ("rd_t001", "none")) if v_ in VID):
            y = synth(it["sid"], v, m_, nfr_of(it["wav"])); add("val_" + v, it["id"].replace("/", "_"), it["sid"], v, y, it["wav"], it["id"])
dur_mean = collections.defaultdict(list)
for it in items:
    if it["split"] == "train" and it["kind"] == "real": dur_mean[it["sid"]].append(len(it["wav"]) / SR)
for s in sids:
    for f in (0.6, 1.0, 1.5):
        n = max(4, int(round(np.mean(dur_mean[s]) * f * SR / HOP)) + 1); add(f"len{f}", s, s, "alice", synth(s, "alice", "seedvc", n))
rows_v = [r for r in rows]
# ---- Piper round 1 (Alice voice) on the val sounds, plus real val clips as REAL
piper = []
if not a.no_piper:
    for s in sids:
        pth = f"{P}/round1/synth/A/step5500/tgt/{s}_tgt.wav"
        if os.path.exists(pth):
            y, sr = sf.read(pth, dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
            v = next((i for i in items if i["split"] == "val" and i["sid"] == s), None)
            r = {"set": "piper", "name": s, "sid": s, "voice": "alice", "path": os.path.abspath(pth), "m": meas(y, s)}
            if v is not None: r["mcd"] = mcd(y, v["wav"]); r["mrs"] = mrs(y, v["wav"])
            rows.append(r)
real_rows = []
for it in items:
    if it["split"] in ("val", "take", "pair"):
        p = f"{out}/REAL_{it['split']}__{it['id'].replace('/', '_')}.wav"; sf.write(p, it["wav"], SR)
        real_rows.append({"set": "real_" + it["split"], "name": it["id"], "sid": it["sid"], "voice": it["voice"], "path": os.path.abspath(p), "m": meas(it["wav"], it["sid"])})
rows += real_rows
# ---- listener
if not a.no_listener:
    from score import score_items
    sc = score_items("critic/model_v2", [{"path": r["path"], "sid": r["sid"], "spk": r["voice"], "source": r["set"]} for r in rows], asr=False)
    for r, s in zip(rows, sc): r["top1"] = s["rank_intended"] == 1; r["top3"] = s["rank_intended"] <= 3; r["p"] = s["p_intended"]; r["heard"] = s["top1"]
# ---- listener v3 (newest scorer in round2/listener; v4 used instead if round2/listener_v4/scorer.py exists)
if not a.no_listener:
    LD = f"{P}/round2/listener_v4" if os.path.exists(f"{P}/round2/listener_v4/export/listener_v4.pt") and False else f"{P}/round2/listener"
    sys.path.insert(0, LD)
    for mname in ("sys",): pass
    import importlib; feats = importlib.import_module("feats"); from scorer import load_scorer
    mdl = load_scorer(f"{LD}/model_real_conv.pt", f"{LD}/hf_home", "cuda"); lsids = mdl.sids
    for r in rows:
        y = torch.tensor(feats.load16(r["path"]))[None].cuda()
        with torch.no_grad(): pr = mdl(y).exp()[0].cpu().numpy()
        order = np.argsort(-pr[:47]); pi = float(pr[lsids.index(r["sid"])]); r["p3"] = pi; r["top1_3"] = lsids[order[0]] == r["sid"]; r["top3_3"] = r["sid"] in [lsids[j] for j in order[:3]]; r["listener_dir"] = LD
# ---- summary
def mean(x): x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]; return float(np.mean(x)) if x else None
sets = collections.defaultdict(list)
for r in rows: sets[r["set"]].append(r)
summ = {"floor_real_vs_real": {"n": len(floor), "mcd": mean([f["mcd"] for f in floor]), "mrs": mean([f["mrs"] for f in floor])}}
for k, rs in sets.items():
    vo = [r for r in rs if r["sid"] in VOICED]
    summ[k] = {"n": len(rs), "mcd": mean([r.get("mcd") for r in rs]), "mrs": mean([r.get("mrs") for r in rs]), "top1": mean([r.get("top1") for r in rs]),
               "top3": mean([r.get("top3") for r in rs]), "p": mean([r.get("p") for r in rs]), "v3_top1": mean([r.get("top1_3") for r in rs]), "v3_top3": mean([r.get("top3_3") for r in rs]), "v3_p": mean([r.get("p3") for r in rs]), "dur": mean([r["m"]["dur"] for r in rs]),
               "voiced_n": len(vo), "hnr_voiced": mean([r["m"]["hnr"] for r in vo]), "hnr_voiced_median": float(np.median([r["m"]["hnr"] for r in vo if r["m"]["hnr"] is not None] or [np.nan])), "floor_db_voiced": mean([r["m"]["floor_db"] for r in vo]),
               "floor_db_all": mean([r["m"]["floor_db"] for r in rs])}
json.dump({"summary": summ, "rows": [{k: v for k, v in r.items()} for r in rows], "args": vars(a)}, open(f"{out}/results.json", "w"), default=float)
for k, v in summ.items(): print(k, json.dumps({a_: (round(b, 3) if isinstance(b, float) else b) for a_, b in v.items()}))
