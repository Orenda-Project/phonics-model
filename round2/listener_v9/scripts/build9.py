"""Listener v9 data builder (CPU). Writes, under listener_v9/work/:
  v9_pos.jsonl     new adult isolated positives, registry format + field tier in {clean, all}   ("clean" rows are also in "all")
  v9_neg.jsonl     new negatives (owner-rated WRONG vc_aug takes), neg6 format
  v9_regfix.json   registry-id -> {action: cut|drop, path}  (vowel-carrying m/n/sh/l/y iso clips judged by speaker_r10 cleanvow map.tsv)
  v9_stats.json    counts per source and tier, and every exclusion reason
Rules: train split only; a source whose speaker is a val/test speaker of the listener registry, or whose waveform matches (ncc >= 0.8) any val/test/ear/Chaski-test clip, is dropped
(the speaker-model 'iso' set also holds voice conversions of val/test web speakers).  Children: nothing added.
usage: nice -n 10 python -I build9.py"""
import os, sys, json, pickle, collections, numpy as np, scipy.signal as ss
R = os.path.expanduser("~/kamal/phonics-model/round2"); KM = os.path.dirname(R); W = R + "/listener_v9/work"; os.makedirs(W, exist_ok=True)
sys.path.insert(0, R + "/listener_v4/scripts"); from data import load16; from v4lib import SIDS, S2I
MIX = R + "/speaker_r10/data/mix"; FIVE = {"cons-m", "cons-n", "digraph-sh", "cons-l", "cons-y"}
st = collections.defaultdict(int); why = collections.defaultdict(int)
reg = [json.loads(l) for l in open(R + "/listener_v6/registry6.jsonl")] + [json.loads(l) for l in open(R + "/listener_v7/work/registry7_extra.jsonl")]
train_spk = {r["spk"] for r in reg if r["split"] == "train"}; other_spk = {r["spk"] for r in reg if r["split"] != "train"}
# ---------- leak-check candidates: every non-train registry clip (not hillenbrand) + pairs7 pos waves of val / T1c / chk / ear
cand = []
for r in reg:
    if r["src"] != "hillenbrand" and r["split"] != "train": cand.append((r["sid"], load16(r["path"])))
pk = pickle.load(open(R + "/listener_v7/work/pairs7.pkl", "rb")); seen = set()
for p in pk:
    if p["type"] != "pos" or p["set"] not in ("val", "T1c", "chk", "ear") or (p["set"], p["tag"]) in seen: continue
    seen.add((p["set"], p["tag"])); cand.append((SIDS[p["accept"][0]], p["wave"]))
nz = lambda x: (x - x.mean()) / (np.linalg.norm(x - x.mean()) + 1e-9)
cand = [(s, nz(np.asarray(w, np.float32))) for s, w in cand]; print("leak candidates", len(cand), flush=True)
def leak(wave16, sid, thr=0.8):
    a = nz(np.asarray(wave16, np.float32)); m = 0.0
    for s, b in cand:
        if s != sid or not (0.5 < len(a) / max(1, len(b)) < 2.0): continue
        m = max(m, float(ss.fftconvolve(a, b[::-1], mode="full").max()))
    return m >= thr
# ---------- iso source table (iso_{k:05d}.wav = k-th public train item of items8)
d = pickle.load(open(R + "/speaker_tiny/data/items8.pkl", "rb")); BAD = {"readingcraft", "human_teacher"}
tr = [i for i in d["items"] if i["split"] == "train" and i["coll"] not in BAD]
def item_spk(i): return "chk_" + i["id"].split("_")[1] if i["coll"] == "chaski" else i["srcspk"]
iso = {}
for k, i in enumerate(tr):
    f = f"iso_{k:05d}.wav"; sp = item_spk(i)
    iso[f] = dict(item=i, spk=sp, ok=(sp in train_spk and sp not in other_spk), real=i["id"].startswith(("real/", "chaski/")))
# ---------- map.tsv (cleanvow): action per file; applies to the ear-faulted m n sh l y only
cmap = {}
for l in open(R + "/speaker_r10/data/mix/cleanvow/map.tsv"):
    f, sid, act = l.rstrip("\n").split("\t")[:3]; cmap[f] = (sid, act)
CV = R + "/speaker_r10/data/mix/cleanvow/wavs"
def fate(fname, sid, src_file):
    """-> (path or None, note) for an iso/aug file of one of the five sounds, else (orig, 'untouched')"""
    if sid not in FIVE: return "orig", "untouched"
    if fname in cmap:
        act = cmap[fname][1]
        if act == "keep": return "orig", "keep"
        if act == "cut" and os.path.exists(f"{CV}/cv_{fname}"): return f"{CV}/cv_{fname}", "cut"
        return None, "drop"
    # variant not in the map: follow its source (only a clean source may pass; a cut source cannot be re-cut for a pitch/tempo variant)
    if src_file in cmap and cmap[src_file][1] == "keep": return "orig", "keep_via_source"
    return None, "drop_not_in_map"
pos = []
def add(**r):
    r.setdefault("accept", [r["sid"]]); r.setdefault("grp", "adult"); r.setdefault("accent", "?"); r.setdefault("split", "train"); r.setdefault("arm", "v9"); pos.append(r)
# ---------- 1. registry fix (existing training positives that are map-judged iso clips)
regfix = {}; rid2iso = {}
for f, v in iso.items():
    i = v["item"]
    rid = ("chk/" + i["id"].split("/")[1].replace("_audio.wav", "").replace(i["id"].split("_")[1] + "_x", i["id"].split("_")[1] + "_x", 1)) if False else i["id"]
    rid2iso[rid] = f
cm = collections.Counter()
for r in reg:
    if r["split"] != "train" or r["sid"] not in FIVE: continue
    rid = r["id"]
    if rid.startswith("chk/"):   # chk/x62_chk_10007505151_JEHPl  <->  chaski/x62_10007505151_x62_JEHPl_audio.wav
        a = rid.split("/")[1].split("_"); rid = f"chaski/{a[0]}_{a[2]}_{a[0]}_{a[3]}_audio.wav"
    f = rid2iso.get(rid)
    if f is None: cm["registry_row_not_an_iso_source"] += 1; continue
    if f not in cmap: cm["iso_not_in_map"] += 1; continue
    act = cmap[f][1]
    if act == "keep": cm["keep"] += 1
    elif act == "cut" and os.path.exists(f"{CV}/cv_{f}"): regfix[r["id"]] = dict(action="cut", path=f"{CV}/cv_{f}"); cm["cut"] += 1
    else: regfix[r["id"]] = dict(action="drop"); cm["drop"] += 1
print("registry fix", dict(cm), flush=True)
# ---------- 2. aug_safe variants (kept, owner ear-approved)
M = [json.loads(l) for l in open(R + "/aug_safe/manifest.jsonl")]; M = [m for m in M if m["status"] == "kept"]
ok_cache = {}; n_aug = collections.Counter()
for m in M:
    src = m["source"]; v = iso[src]; sid = m["sound"]
    if not v["ok"]: why["aug_source_speaker_is_val_or_test"] += 1; continue
    p, note = fate(m["file"], sid, src)
    if p is None: why["aug_vowel_" + note] += 1; continue
    p = f"{R}/aug_safe/wavs/{m['file']}" if p == "orig" else p
    tier = "clean" if (v["real"] and v["item"]["coll"] in ("chaski",)) else "all"   # chaski CC BY 4.0 real clips only; polyu real = public web unaudited, converted voices = ElevenLabs/VC chain
    add(id="aug/" + m["file"], path=p, sid=sid, spk="aug_" + m["speaker"] + "_" + item_spk(v["item"]), src="aug_safe:" + v["item"]["coll"] + (":real" if v["real"] else ":conv"), tier=tier, vowel_fix=note)
    n_aug[(tier, v["item"]["coll"], "real" if v["real"] else "conv", note)] += 1
print("aug_safe", dict(n_aug), flush=True)
# ---------- 3. VCTK cuts (CC BY 4.0, owner-approved)
for l in open(R + "/vctk_cuts/manifest_approved.jsonl"):
    m = json.loads(l); p = f"{R}/vctk_cuts/wavs_approved/{m['file']}"
    if m["sound"] not in S2I or not os.path.exists(p): why["vctk_bad_sound_or_missing"] += 1; continue
    add(id="vctk/" + m["file"], path=p, sid=m["sound"], spk=m["speaker"], src="vctk_cut", tier="clean", dur=m["cut_len_s"])
# ---------- 4. harvest r2 approved (research tier, internal)
for l in open(KM + "/harvest/r2/approved.jsonl"):
    m = json.loads(l); p = f"{KM}/harvest/r2/clips/{m['spk']}/{m['sid']}/{m['clip']}.wav"
    if m["sid"] not in S2I or not os.path.exists(p): why["harvest_missing"] += 1; continue
    if m.get("age") != "adult": why["harvest_not_adult"] += 1; continue
    if leak(load16(p), m["sid"]): why["harvest_leak"] += 1; continue
    add(id="harv/" + m["clip"], path=p, sid=m["sid"], spk="harv_" + m["spk"], src="harvest_r2:" + m["tier"], tier="all")
# ---------- 5. vc_aug approved takes (correct) and owner-rated WRONG takes (negatives)
V = R + "/vc_aug"; man = {}
for l in open(V + "/manifest.jsonl"): m = json.loads(l); man[m["take_id"]] = m
src_ok = {}
def vsrc_ok(m):
    s = m["source"]["src_id"]
    if s not in src_ok:
        p = f"{V}/src/{s}.wav"; src_ok[s] = os.path.exists(p) and not leak(load16(p), m["sound_spk"])
    return src_ok[s]
for l in open(V + "/approved.jsonl"):
    m = json.loads(l)
    if "web_unverified_licence" in m["licence_flags"] or m["sound_spk"] not in S2I: continue
    if not vsrc_ok(m): why["vcaug_source_leak_or_missing"] += 1; continue
    add(id="vcaug/" + m["take_id"], path=f"{V}/{m['wav']}", sid=m["sound_spk"], spk="vcaug_" + m["target_voice"]["vctk_id"], src="vc_aug", tier="all")
neg = []
for l in open(KM + "/../REVIEWS_PLACEHOLDER") if False else []: pass
rev = os.path.join(R, "listener_v9", "work", "vc_aug_ear_review.txt")   # copied from the repo reviews/ file (verdict text only)
if os.path.exists(rev):
    for l in open(rev):
        a = [x.strip() for x in l.split("|")]
        if len(a) >= 4 and a[3] == "Wrong" and a[2].startswith("so_") and a[2] in man:
            m = man[a[2]]
            if vsrc_ok(m): neg.append(dict(id="vcwrong/" + a[2], path=f"{V}/{m['wav']}", intended=m["sound_spk"], spk="vcaug_" + m["target_voice"]["vctk_id"], kind="vcaug_wrong", split="train", tier="all"))
            else: why["vcaug_wrong_source_leak"] += 1
for r in pos: st[(r["tier"], r["src"].split(":")[0] + ("" if not r["src"].count(":") else ":" + r["src"].split(":")[1]))] += 1
stats = dict(pos_by_tier_src={f"{k[0]}|{k[1]}": v for k, v in sorted(st.items())}, pos_total=len(pos), pos_clean=sum(r["tier"] == "clean" for r in pos), neg=len(neg),
             regfix=dict(cm), exclusions=dict(why), aug_detail={"|".join(map(str, k)): v for k, v in n_aug.items()},
             sounds_clean=len({r["sid"] for r in pos if r["tier"] == "clean"}), sounds_all=len({r["sid"] for r in pos}))
with open(W + "/v9_pos.jsonl", "w") as f:
    for r in pos: f.write(json.dumps(r) + "\n")
with open(W + "/v9_neg.jsonl", "w") as f:
    for r in neg: f.write(json.dumps(r) + "\n")
json.dump(regfix, open(W + "/v9_regfix.json", "w")); json.dump(stats, open(W + "/v9_stats.json", "w"), indent=1); print(json.dumps(stats, indent=1))
