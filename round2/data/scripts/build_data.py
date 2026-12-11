"""Round 2 Task A: build the unified dataset. Run on spark with .venv-a, from round2/data/scripts:
   python build_data.py            (writes ../clips/, ../manifest.jsonl, ../negatives.jsonl, ../build_log.json)
Reads (read-only): refdata/, webharvest/, round1/data/, vc-phon/srcwav, studio takes copied to round2/data/studio_src/.
All data is tier=research (internal only). Rows derived from the reference course are flagged restricted=readingcraft."""
import sys, os, json, csv, shutil, hashlib, collections
sys.dont_write_bytecode = True
import numpy as np, soundfile as sf, librosa
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drift_lib
ROOT = os.path.expanduser("~/kamal/phonics-model")
R2 = os.path.join(ROOT, "round2", "data")
CL = os.path.join(R2, "clips")
SRCWAV = os.path.expanduser("~/kamal/vc-phon/srcwav")
OUTSR = 22050

INV = {r["sid"]: r for r in csv.DictReader(open(os.path.join(ROOT, "refdata", "en.tsv"), encoding="utf-8"), delimiter="\t")}
IPA_UK = {s: r["ipa_uk"] for s, r in INV.items()}

WEB_SHORT = {"Read Naturally": "readnaturally", "PolyU": "polyu", "jbdowse": "jbdowse", "Wikimedia": "wikimedia", "Newcastle": "newcastle",
             "GitHub bblodget": "gh_letter_sounds", "GitHub Viral169": "gh_soundscript"}
def web_short(s):
    for k, v in WEB_SHORT.items():
        if s.startswith(k):
            return v
    return "web_other"

METHOD = {"Seed-VC": "seedvc", "Seed-VC f0 44k": "seedvc_f0", "Chatterbox VC": "chatterbox_vc", "Praat pitch+formant shift": "praat",
          "kNN-VC": "knnvc", "OpenVoice v2": "openvoice", "CosyVoice3 VC": "cosyvoice_vc"}
def voice_of(label):
    l = label.lower()
    if "alice" in l: return "alice"
    if "bf_emma" in l: return "emma"
    if "af_bella" in l: return "bella"
    if "bm_george" in l: return "george"
    if "af_heart" in l: return "heart"
    raise ValueError(label)
VOICE_INFO = {"alice": ("British", "woman, ElevenLabs Alice reference"), "emma": ("British", "woman, Kokoro bf_emma"),
              "heart": ("American", "woman, Kokoro af_heart"), "bella": ("American", "higher woman (child-friendly pitch), Kokoro af_bella"),
              "george": ("British", "man, Kokoro bm_george")}

def to_mono_22k(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != OUTSR:
        y = librosa.resample(y, orig_sr=sr, target_sr=OUTSR)
    return y

def click_cut(y, sr=OUTSR):
    """Seed-VC start click: if the file starts loud (within 20 ms), zero the first 0.13 s, then re-trim (vcreview retrim_trial.py rule)."""
    H, W = 110, 441
    def env(x):
        n = max(1, 1 + (len(x) - W) // H)
        idx = np.arange(W)[None, :] + H * np.arange(n)[:, None]
        return 20 * np.log10(np.sqrt((np.pad(x, (0, max(0, idx.max() + 1 - len(x))))[idx] ** 2).mean(1)) + 1e-9)
    e = env(y)
    cut = bool((e > e.max() - 40)[:4].any())
    if cut:
        y = y.copy(); y[: int(0.13 * sr)] = 0
        e2 = env(y)
        act = np.where(e2 > e2.max() - 40)[0]
        a, b = max(0, act[0] * H - 660), min(len(y), act[-1] * H + W + 660)
        y = y[a:b]
    return y, cut

def write(path, y):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, y.astype(np.float32), OUTSR, subtype="PCM_16")

def rel(p):
    return os.path.relpath(p, R2)

def ncc(a, b):
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    if len(a) < len(b): a, b = b, a
    n = len(a) + len(b)
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    return float(c[: len(a) - len(b) + 1].max() / len(b))

def feat_job(args):
    key, src, conv, sid, method = args
    try:
        S = drift_lib.clipfeat(src); C = drift_lib.clipfeat(conv)
        d, fl = drift_lib.drift(sid, S, C, method)
        return key, d, fl, None
    except Exception as ex:
        return key, None, [], repr(ex)

def main():
    log = {}
    rows = []                      # manifest rows
    # ---------------- 1. real clips -> clips/real/<spk>/ ----------------
    real_by_id = {}
    def add_real(src_path, spk, name, sid, collection, accent, source_desc, extra):
        dst = os.path.join(CL, "real", spk, name + ".wav")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        y = to_mono_22k(src_path)
        write(dst, y)
        rid = f"real/{spk}/{name}"
        r = {"id": rid, "path": rel(dst), "sid": sid, "ipa": IPA_UK[sid], "kind": "real", "method": "none", "voice": spk,
             "source_clip_id": rid, "src_group": f"{spk}:{sid}", "src_speaker": spk, "source_collection": collection,
             "accent": accent, "duration": round(len(y) / OUTSR, 3), "drift": None, "flags": [], "tier": "research",
             "restricted": "readingcraft" if collection == "readingcraft" else None, "source_desc": source_desc, "batch": "real"}
        r.update(extra)
        rows.append(r); real_by_id[rid] = r
        return r
    for l in open(os.path.join(ROOT, "refdata", "manifest.jsonl")):
        m = json.loads(l)
        if m["source"] == "human_ak2":
            spk, coll = "rd_t001", "human_teacher"
        elif m["source"] == "readingcraft":
            spk, coll = "rd_r001", "readingcraft"
        else:
            raise ValueError(m["source"])
        name = os.path.splitext(os.path.basename(m["path"]))[0]
        add_real(os.path.join(ROOT, "refdata", m["path"]), spk, name, m["sid"], coll, m.get("accent", "unknown"),
                 m["source"], {"upstream_flags": [], "origin_id": "refdata/" + m["path"]})
    for l in open(os.path.join(ROOT, "webharvest", "manifest.jsonl")):
        m = json.loads(l)
        spk = "wh_" + m["spk"].split("_", 1)[1]
        name = os.path.splitext(os.path.basename(m["path"]))[0]
        add_real(os.path.join(ROOT, "webharvest", m["path"]), spk, name, m["sid"], "web_" + web_short(m["source"]), m.get("accent", "unknown"),
                 m["source"], {"upstream_flags": m.get("flags", []), "origin_id": "webharvest/" + m["path"], "licence_note": m.get("licence")})
    log["real"] = len(real_by_id)

    # ---------------- 2. match owner source cuts to real clips ----------------
    studio = json.load(open(os.path.join(R2, "studio_vc_takes.json")))
    owner_names = sorted({r["text"].replace("from ", "") for r in studio})
    owner_sid = {}
    for r in studio:
        owner_sid[r["text"].replace("from ", "")] = r["sid"]
    owner_match = {}
    for nm in owner_names:
        sid = owner_sid[nm]
        spk = "rd_t001" if nm.startswith("human-") else "rd_r001"
        a = librosa.load(os.path.join(SRCWAV, nm + ".wav"), sr=16000)[0]
        best = (None, -1)
        for rid, r in real_by_id.items():
            if r["src_speaker"] == spk and r["sid"] == sid:
                b = librosa.load(os.path.join(R2, r["path"]), sr=16000)[0]
                c = ncc(a, b)
                if c > best[1]: best = (rid, c)
        owner_match[nm] = {"sid": sid, "spk": spk, "real_id": best[0], "ncc": round(best[1], 3)}
    log["owner_match"] = owner_match
    # ---------------- 3. studio converted takes ----------------
    jobs = []
    conv_rows = []
    nclick = 0
    for r in studio:
        method = METHOD[r["model"]]; voice = voice_of(r["voice"])
        nm = r["text"].replace("from ", "")
        om = owner_match[nm]
        y = to_mono_22k(os.path.join(R2, "studio_src", r["file"]))
        click = False
        if method in ("seedvc", "seedvc_f0"):
            y, click = click_cut(y); nclick += int(click)
        dst = os.path.join(CL, "conv", method, voice, nm + ".wav")
        write(dst, y)
        real = real_by_id[om["real_id"]]
        coll = real["source_collection"]
        row = {"id": f"conv/studio{r['n']}/{r['sid']}", "path": rel(dst), "sid": r["sid"], "ipa": IPA_UK[r["sid"]], "kind": "converted",
               "method": method, "voice": voice, "source_clip_id": real["id"] if om["ncc"] > 0.8 else "owner_cut/" + nm,
               "source_owner_cut": nm, "source_match_ncc": om["ncc"], "src_group": real["src_group"], "src_speaker": real["src_speaker"],
               "source_collection": coll, "accent": VOICE_INFO[voice][0], "voice_desc": VOICE_INFO[voice][1],
               "duration": round(len(y) / OUTSR, 3), "tier": "research", "restricted": "readingcraft" if coll == "readingcraft" else None,
               "batch": "studio", "studio_take": r["n"], "flags": (["click_cut"] if click else []), "info_flags": (["click_cut"] if click else [])}
        conv_rows.append(row)
        jobs.append((row["id"], os.path.join(SRCWAV, nm + ".wav"), os.path.join(R2, row["path"]), r["sid"], method))
    log["click_cut_applied"] = nclick
    # ---------------- 4. round 1 converted training clips ----------------
    rep = {x["id"]: x for x in json.load(open(os.path.join(ROOT, "round1/data/vc_post_report.json")))}
    allreal = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "round1/data/all_real.jsonl"))}
    r1dir = os.path.join(ROOT, "round1/data/wavs_A")
    # map round1 ids to our real ids
    def real_id_from_round1(rid1):
        a = allreal[rid1]
        if a["origin"] == "webharvest":
            spk = "wh_" + os.path.basename(os.path.dirname(a["path"])).split("_", 1)[1]
        else:
            spk = a["spk"]
        name = os.path.splitext(os.path.basename(a["path"]))[0]
        return f"real/{spk}/{name}"
    nr1 = 0
    kept = {l.split("|")[0] for l in open(os.path.join(ROOT, "round1/data/metadata_A.csv")) if l.strip()}  # the 244 clips round 1 trained on (24 were dropped by its drift filter)
    for fn in sorted(os.listdir(r1dir)):
        if fn not in kept:
            continue
        rid1 = fn[:-4]
        rr = rep[rid1]
        real = real_by_id[real_id_from_round1(rid1)]
        method = "seedvc_f0" if rr["variant"].startswith("f0") else "seedvc"
        y = to_mono_22k(os.path.join(r1dir, fn))
        dst = os.path.join(CL, "conv", "round1_" + method, "alice", real["id"].replace("real/", "").replace("/", "__") + ".wav")
        write(dst, y)
        coll = real["source_collection"]
        row = {"id": "conv/round1/" + real["id"].replace("real/", ""), "path": rel(dst), "sid": real["sid"], "ipa": real["ipa"], "kind": "converted",
               "method": method, "voice": "alice", "source_clip_id": real["id"], "src_group": real["src_group"], "src_speaker": real["src_speaker"],
               "source_collection": coll, "accent": "British", "voice_desc": VOICE_INFO["alice"][1], "duration": round(len(y) / OUTSR, 3),
               "tier": "research", "restricted": "readingcraft" if coll == "readingcraft" else None, "batch": "round1",
               "flags": [], "info_flags": ["round1_cropped_to_source_length", "round1_drift_filtered"]}
        conv_rows.append(row); nr1 += 1
        jobs.append((row["id"], os.path.join(R2, real["path"]), os.path.join(R2, row["path"]), real["sid"], method))
    log["round1_converted"] = nr1
    # ---------------- 5. drift measures (parallel) ----------------
    with Pool(14) as pool:
        res = pool.map(feat_job, jobs, chunksize=8)
    byk = {k: (d, fl, err) for k, d, fl, err in res}
    nerr = 0
    for row in conv_rows:
        d, fl, err = byk[row["id"]]
        if err:
            row["drift"] = None; row["flags"].append("drift_measure_failed"); nerr += 1
        else:
            row["drift"] = d; row["flags"] += fl
        row["n_drift_flags"] = len([f for f in row["flags"] if f not in ("click_cut", "drift_measure_failed")])
    log["drift_errors"] = nerr
    rows += conv_rows
    for r in rows:
        r.setdefault("n_drift_flags", 0)
    with open(os.path.join(R2, "manifest.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ---------------- 6. negatives ----------------
    neg = []
    # 6a. Jugnu known-wrong
    for l in open(os.path.join(ROOT, "refdata", "known_wrong.jsonl")):
        m = json.loads(l)
        name = os.path.splitext(os.path.basename(m["path"]))[0]
        dst = os.path.join(CL, "neg_jugnu", name + ".wav")
        y = to_mono_22k(os.path.join(ROOT, "refdata", m["path"])); write(dst, y)
        neg.append({"id": f"neg/jugnu/{name}", "path": rel(dst), "neg_type": "jugnu_known_wrong", "intended_sid": m["sid"], "true_sid": None,
                    "why": "Jugnu TTS letter sound; by our reading 17 of 23 have a schwa tail or are too long (refdata/REPORT.md), so the set is labelled wrong, not every clip",
                    "duration": round(len(y) / OUTSR, 3), "lineage": "jugnu", "tier": "research"})
    # 6b. Piper letter names and added vowels
    for m in json.load(open(os.path.join(R2, "piper_negs_raw.json"))):
        name = os.path.splitext(os.path.basename(m["path"]))[0]
        y = to_mono_22k(m["path"])
        neg.append({"id": f"neg/piper/{name}", "path": rel(m["path"]), "neg_type": m["kind"], "intended_sid": m["intended_sid"], "true_sid": None,
                    "why": m["why"], "text": m["text"], "variant": m["variant"], "duration": round(len(y) / OUTSR, 3), "lineage": "piper", "tier": "research"})
    # 6c. near-miss: a REAL clip of X presented as intended Y
    PAIRS = [("cons-f", "digraph-th-quiet"), ("cons-v", "digraph-th-voiced"), ("cons-s", "cons-z"), ("cons-m", "cons-n"),
             ("short-e", "short-i"), ("stop-b", "stop-p"), ("stop-d", "stop-t"), ("stop-g", "stop-ck")]
    other = {}
    for a, b in PAIRS:
        other[a] = b; other[b] = a
    for r in rows:
        if r["kind"] == "real" and r["sid"] in other:
            y_sid = other[r["sid"]]
            neg.append({"id": f"neg/near/{r['id'].replace('real/','')}__as__{y_sid}", "path": r["path"], "neg_type": "near_miss", "intended_sid": y_sid,
                        "true_sid": r["sid"], "why": f"a real clip of {r['sid']} presented as {y_sid} (confusable pair)", "source_clip_id": r["id"],
                        "duration": r["duration"], "lineage": r["src_speaker"], "src_group": r["src_group"], "tier": "research",
                        "restricted": r.get("restricted")})
    with open(os.path.join(R2, "negatives.jsonl"), "w") as f:
        for r in neg:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log["negatives"] = dict(collections.Counter(r["neg_type"] for r in neg))
    log["manifest_rows"] = len(rows)
    json.dump(log, open(os.path.join(R2, "build_log.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "owner_match"}, indent=1))

if __name__ == "__main__":
    main()
