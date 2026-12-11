"""Apply the quality filter (decide_lib) to every measured clip of the CHOSEN method per sound, write clips/<voice>/, manifest.jsonl, rejects.jsonl, stats.json. .venv-a
  decide.py            (re-run any time; clips/ is rebuilt)"""
import sys, os, json, glob, shutil, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import decide_lib as D
import numpy as np
V = os.path.expanduser("~/kamal/phonics-model/round2/voices")
MM = json.load(open(V + "/work/method_map.json"))   # {"by_class": {...}, "by_sid": {...}}
SRC = {r["name"]: r for r in map(json.loads, open(V + "/work/sources.jsonl"))}
VO = {x["voice"]: x for x in json.load(open(V + "/refs/voices.json"))}
def chosen(sid): return MM["by_sid"].get(sid) or MM["by_class"][D.klass(sid)]
rows = []
for f in glob.glob(V + "/work/qf/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["method"] == chosen(r["sid"]) and r["name"] in SRC: rows.append(r)
shutil.rmtree(V + "/clips", ignore_errors=True)
man, rej = [], []
for r in sorted(rows, key=lambda r: (r["voice"], r["name"])):
    s = SRC[r["name"]]; vo = VO[r["voice"]]; why = D.reasons(r)
    base = {"id": f"conv/r2v/{r['voice']}/{r['name'].replace('real__', '')}", "sid": r["sid"], "ipa": s["ipa"], "kind": "converted", "method": r["method"], "voice": r["voice"],
            "source_clip_id": s["src"], "src_group": f"{s['speaker']}:{s['sid']}", "src_speaker": s["speaker"], "source_collection": s["collection"], "accent": vo["accent"],
            "src_accent": s["accent"], "voice_desc": vo["label"], "voice_group": vo["group"], "duration": r["dur"], "tier": "research", "restricted": s["restricted"], "batch": "round2_voices",
            "split": s["split"], "split_role": s["role"], "drift": r["drift"],
            "quality": {k: r[k] for k in ("content_ratio", "env_corr", "hnr_src", "hnr_conv", "cos_tgt", "cos_src", "f0_conv", "click_db")}}
    if why:
        base["flags"] = r["flags"]; base["reject_reasons"] = why; rej.append(base)
    else:
        p = f"clips/{r['voice']}/{r['name'].replace('real__', '')}.wav"; os.makedirs(os.path.dirname(f"{V}/{p}"), exist_ok=True)
        shutil.copy(f"{V}/out/{r['method']}/{r['voice']}/{r['name']}.wav", f"{V}/{p}")
        base["path"] = p; base["flags"] = []; base["info_flags"] = ["round2v_cropped_to_source_length", "round2v_quality_filtered"]; base["n_drift_flags"] = 0
        man.append(base)
with open(V + "/manifest.jsonl", "w") as f:
    for m in man: f.write(json.dumps(m) + "\n")
with open(V + "/rejects.jsonl", "w") as f:
    for m in rej: f.write(json.dumps(m) + "\n")
st = {"made": len(rows), "kept": len(man), "rejected": len(rej), "by_voice": {}, "by_sid": {}, "by_class": {}, "by_method_class": {}, "reasons": collections.Counter(x for m in rej for x in m["reject_reasons"])}
def bump(d, k, kept): d.setdefault(k, {"made": 0, "kept": 0})["made"] += 1; d[k]["kept"] += int(kept)
allr = [(m, True) for m in man] + [(m, False) for m in rej]
for m, ok in allr:
    bump(st["by_voice"], m["voice"], ok); bump(st["by_sid"], m["sid"], ok); bump(st["by_class"], D.klass(m["sid"]), ok); bump(st["by_method_class"], f"{m['method']}|{D.klass(m['sid'])}", ok)
st["reasons_by_voice"] = {v: dict(collections.Counter(x for m in rej if m["voice"] == v for x in m["reject_reasons"])) for v in VO}
st["reasons_by_class"] = {k: dict(collections.Counter(x for m in rej if D.klass(m["sid"]) == k for x in m["reject_reasons"])) for k in ["stop", "unvoiced_fricative", "voiced_fricative", "sonorant", "vowel"]}
st["sounds_covered_per_voice"] = {v: len({m["sid"] for m in man if m["voice"] == v}) for v in VO}
st["kept_by_split"] = dict(collections.Counter(m["split"] for m in man)); st["kept_restricted_rc"] = sum(1 for m in man if m["restricted"])
st["mean_cos_tgt_minus_src"] = {v: round(float(np.mean([m["quality"]["cos_tgt"] - m["quality"]["cos_src"] for m in man if m["voice"] == v])), 3) for v in VO if any(m["voice"] == v for m in man)}
st["method_map"] = MM; st["thresholds"] = {"hnr_min": D.HNR_MIN, "hnr_drop": D.HNR_DROP, "content_max": D.CONTENT_MAX, "env_min": D.ENV_MIN}
json.dump(st, open(V + "/stats.json", "w"), indent=1)
print(json.dumps({k: st[k] for k in ("made", "kept", "rejected", "reasons", "kept_by_split")}, indent=0)); print(st["sounds_covered_per_voice"])
