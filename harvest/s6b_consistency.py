"""Step 6b: cue C = cross-video agreement. Items of one speaker that were labelled from order in video A are compared (wav2vec2 layer-8
mean embedding, speaker-standardised) with every labelled item of the same speaker in another video B; if the nearest neighbour in B carries the
same sound id, that is a second, independent alignment agreeing. 'check' items with order + C are promoted to accepted.
usage: python s6b_consistency.py   (all sources with cands/, grouped by speaker)"""
import os, sys, json, csv, glob
os.environ["HF_HOME"] = os.path.expanduser("~/kamal/phonics-model/hf-cache")
import numpy as np, soundfile as sf, torch, librosa
from transformers import AutoModel
src = {r["id"]: r for r in csv.DictReader(open("sources.csv"))}
model = AutoModel.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft").cuda().eval().half()
def emb(y):
    y = librosa.resample(y, orig_sr=22050, target_sr=16000); y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad():
        h = model(torch.tensor(y)[None].cuda().half(), output_hidden_states=True).hidden_states[8][0].float().cpu().numpy()
    return h.mean(0)
data = {}
for f in glob.glob("cands/*.json"):
    vid = os.path.basename(f)[:-5]; c = json.load(open(f))
    plan = json.load(open(f"plan/{vid}.json"))
    if plan["mode"] not in ("slots", "order", "chapters", "single"): continue
    y, _ = sf.read(f"audio/{vid}.wav", dtype="float32")
    items = [(k, i, r) for k in ("accepted", "check") for i, r in enumerate(c[k]) if r.get("sid")]
    for k, i, r in items:
        a = int(max(0, r["t0"] - 0.05) * 22050); b = int((r["t1"] + 0.05) * 22050)
        r["_e"] = emb(y[a:b]); r["_pile"] = (k, i); r["cues"] = [x for x in r["cues"] if x not in ("C", "R")]  # C is recomputed every run
    data[vid] = (c, items)
by_spk = {}
for vid, (c, items) in data.items(): by_spk.setdefault(src[vid]["speaker_id"], []).append(vid)
def strong(r): return len([x for x in r["cues"] if x not in ("O", "O~", "C", "R")]) >= 1 and r["cues"][0].startswith("O")
report = {}
for spk, vids in by_spk.items():
    allr = [(v, r) for v in vids for _, _, r in data[v][1]]
    if len(allr) < 12: continue
    E = np.array([r["_e"] for _, r in allr]); mu, sd = E.mean(0), E.std(0) + 1e-6
    for _, r in allr: z = (r["_e"] - mu) / sd; r["_z"] = z / np.linalg.norm(z)
    seeds = [(v, r) for v, r in allr if strong(r)]
    sids = sorted({r["sid"] for _, r in seeds})
    def classify(v, r):
        """nearest per-sound centroid built from seeds of OTHER videos; returns (sid, margin)"""
        sc = {}
        for s in sids:
            zs = [q["_z"] for w, q in seeds if q["sid"] == s and w != v]
            if len(zs) >= 2: m = np.mean(zs, 0); sc[s] = float(r["_z"] @ (m / np.linalg.norm(m)))
        if len(sc) < 3: return None, 0
        o = sorted(sc, key=sc.get, reverse=True)
        return o[0], sc[o[0]] - sc[o[1]]
    # cue R: same-video repetition. The seeds (order + a content cue) of a video form that voice's version of the sound; items close to their centroid get R
    for v in vids:
        sv = [r for w, r in seeds if w == v and r["cues"][0].startswith("O")]
        if len(sv) < 3: continue
        sims = []
        for r in sv:
            others = np.mean([q["_z"] for q in sv if q is not r], 0); sims.append(float(r["_z"] @ (others / np.linalg.norm(others))))
        tau = float(np.percentile(sims, 20)); cen = np.mean([q["_z"] for q in sv], 0); cen /= np.linalg.norm(cen)
        for _, _, r in data[v][1]:
            if any(r is q for q in sv) or "R" in r["cues"]: continue
            if float(r["_z"] @ cen) >= tau and len(r["dec"].split()) <= 3: r["_R"] = True
    ok = tot = 0
    for v, r in seeds:  # leave-one-video-out accuracy of the centroid classifier on the seeds themselves
        p, mg = classify(v, r)
        if p is not None and any(q["sid"] == r["sid"] and w != v for w, q in seeds): tot += 1; ok += (p == r["sid"])
    report[spk] = (ok, tot)
    for v, r in allr:
        p, mg = classify(v, r)
        ntok = len(r["dec"].split())
        if p == r["sid"] and mg >= 0.03 and ntok <= 3 and "C" not in r["cues"]: r["cues"] = r["cues"] + ["C"]
        if r.pop("_R", False) and not (p is not None and p != r["sid"] and mg >= 0.03): r["cues"] = r["cues"] + ["R"]
for v, (c, items) in data.items():
    keep = {"accepted": [], "check": [], "reject": c["reject"]}
    for k, i, r in items:
        # C (centroid) and R (same-video repetition) are weak: they count only together; P, A, T, S count alone
        ok = r["cues"][0].startswith("O") and (any(x in r["cues"] for x in ("P", "A", "T", "S")) or ("C" in r["cues"] and "R" in r["cues"]))
        (keep["accepted"] if ok else keep["check"]).append({kk: vv for kk, vv in r.items() if not kk.startswith("_")})
    json.dump(keep, open(f"cands/{v}.json", "w"))
    print(src[v]["speaker_id"], v, {k: len(x) for k, x in keep.items()})
print("centroid classifier, leave-one-video-out accuracy on seeds:", {k: f"{a}/{b}" for k, (a, b) in report.items()})
