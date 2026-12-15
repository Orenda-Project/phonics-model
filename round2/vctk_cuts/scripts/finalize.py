"""Stage 5: select, normalise, write wavs/, manifest.jsonl, metadata_cuts.csv, REPORT.md.
usage: finalize.py CUTDIR(work/cutX) S6.jsonl OUTROOT [V6_FLOOR]     (venv-h)"""
import os, sys, json, glob, collections, statistics as st
import numpy as np, soundfile as sf, pyloudnorm as pyln
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CUT, S6F, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; FLOOR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02
CAP, PER_SPK = 150, 4; ALONE = 250
R = os.path.expanduser("~/kamal/phonics-model/round2"); IDS = json.load(open(R + "/speaker_piper/scripts/ids2.json"))
cands = [json.loads(l) for f in sorted(glob.glob(CUT + "/cands_*.jsonl")) for l in open(f)]
s6 = {}
for l in open(S6F): r = json.loads(l); s6[r["cand"]] = r
stat = collections.Counter()
for f in glob.glob(CUT + "/stat_*.json"): stat.update(json.load(open(f)))
fails = collections.Counter(); byclass_c = collections.Counter(); byclass_p = collections.Counter()
import cut as C  # klass
for c in cands:
    k = C.klass(c["sound"]); byclass_c[k] += 1
    if c["checks"]["pass"]: byclass_p[k] += 1
    for n, v in c["checks"].items():
        if n != "pass" and v is False: fails[n] += 1
ok = [c for c in cands if c["checks"]["pass"] and c["cand"] in s6]
unscored = sum(1 for c in cands if c["checks"]["pass"] and c["cand"] not in s6)
v6rej = [c for c in ok if s6[c["cand"]]["v6_ver"] < FLOOR]; ok = [c for c in ok if s6[c["cand"]]["v6_ver"] >= FLOOR]
def score(c):
    v = s6[c["cand"]]["v6_ver"]; return 0.35 * c["conf"] + 0.35 * v + 0.1 * (c["stress"] > 0) + 0.1 * (c["position"] in ("pre_pause", "post_pause")) + 0.1 * min(c["dur"] / 0.25, 1)
by = collections.defaultdict(list)
for c in ok: by[c["sound"]].append(c)
os.makedirs(OUT + "/wavs", exist_ok=True)
for f in glob.glob(OUT + "/wavs/*.wav"): os.remove(f)
meter = pyln.Meter(22050); rows = []; man = []; capped = collections.Counter()
for sid, L in sorted(by.items()):
    L.sort(key=score, reverse=True); spk = collections.Counter(); keep = []; seen = set()
    for c in L:
        key = (c["utt"], c["start"])
        if spk[c["speaker"]] >= PER_SPK: capped[sid] += 1; continue
        if len(keep) >= CAP: capped[sid] += 1; continue
        spk[c["speaker"]] += 1; keep.append(c)
    for n, c in enumerate(keep):
        y, sr = sf.read(f"{CUT}/cand_wavs/{c['cand']}", dtype="float32"); assert sr == 22050
        t = np.tile(y, int(np.ceil(0.6 * sr / len(y)))) if len(y) < 0.6 * sr else y
        try: lu = meter.integrated_loudness(t)
        except Exception: lu = -99
        g = 10 ** ((-18 - lu) / 20) if np.isfinite(lu) and lu > -70 else 1.0
        y2 = y * g; pk = np.abs(y2).max(); mode = "lufs"
        if pk > 0.9: y2 = y2 * (0.9 / pk); mode = "lufs_peak_capped"
        fn = f"vctk_{sid}_{n:03d}.wav"; sf.write(f"{OUT}/wavs/{fn}", y2, 22050, subtype="PCM_16")
        s = IDS[sid]; ids = " ".join(map(str, s[:2] + [ALONE, 0] + s[2:]))
        label = c["label"]
        rows.append(f"{fn}|vctk_{c['speaker']}|{ids}")
        man.append(dict(file=fn, utterance=c["utt"] + ".wav", speaker=f"vctk_{c['speaker']}", gender=c["gender"], accent=c["accent"], sound=sid, word=c["word"], position=c["position"], espeak_unit=c["unit"], stress=c["stress"],
                        start=c["start"], end=c["end"], dur=c["dur"], cut_len_s=c["dur"], label=label, norm=mode, loudness_in_lufs=round(float(lu), 1), align_conf=c["conf"], align_mode=c["mode"],
                        checks=c["checks"], voiced_frac=c["voiced_frac"], centroid=c["centroid"], v6_ver=s6[c["cand"]]["v6_ver"], v6_top1=s6[c["cand"]]["v6_top1"], v6_ok=s6[c["cand"]]["v6_ok"], v6_ok5=s6[c["cand"]]["v6_ok5"]))
open(OUT + "/manifest.jsonl", "w").write("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in man))
open(OUT + "/metadata_cuts.csv", "w").write("".join(r + "\n" for r in rows))
# ---- report
cnt = collections.Counter(m["sound"] for m in man); spkc = collections.defaultdict(set)
for m in man: spkc[m["sound"]].add(m["speaker"])
allsnd = sorted(IDS); cl = {s: C.klass(s) for s in allsnd}
pre = collections.Counter(c["sound"] for c in cands); pas = collections.Counter(c["sound"] for c in cands if c["checks"]["pass"])
v6s = collections.defaultdict(list)
for m in man: v6s[m["sound"]].append(m)
trs = ["| sound | class | candidates | passed checks | kept | speakers | v6 top1 = sound | v6 ok (10%) | median dur s |", "|---|---|---|---|---|---|---|---|---|"]
for s in allsnd:
    L = v6s[s]; t1 = sum(m["v6_top1"] == s for m in L); ok10 = sum(m["v6_ok"] for m in L)
    trs.append(f"| {s} | {cl[s]} | {pre[s]} | {pas[s]} | {cnt[s]} | {len(spkc[s])} | {t1}/{len(L)} | {ok10}/{len(L)} | {st.median([m['dur'] for m in L]) if L else 0:.3f} |")
clr = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
for s in allsnd:
    k = clr[cl[s]]; k[0] += pre[s]; k[1] += pas[s]; k[2] += cnt[s]; k[3] += sum(m["v6_top1"] == s for m in v6s[s]); k[4] += sum(m["v6_ok"] for m in v6s[s])
crow = "\n".join(f"| {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]}/{max(v[2],1)} | {v[4]}/{max(v[2],1)} |" for k, v in sorted(clr.items()))
sk = {k: v for k, v in stat.items() if not k.startswith("cand_")}
speakers = sorted({m["speaker"] for m in man}); utts = len({m["utterance"] for m in man})
rep = f"""# vctk_cuts report (machine-made, NOT heard by a human)

Aligner: wav2vec2 phoneme-CTC model facebook/wav2vec2-lv-60-espeak-cv-ft (CPU), forced alignment of espeak-ng en-gb-x-rp phones of the VCTK text with my own numpy CTC Viterbi. Boundaries are midpoints between CTC spikes, clipped by an energy pause mask, so they are about +-20-40 ms accurate. Cuts keep the middle 70 percent of the phone span plus 20 ms context each side, 12 ms fades, no time stretch.
Source audio: speaker_r10/data/mix/wavs (22.05 kHz, read only). Output: 22050 Hz mono PCM_16, loudness -18 LUFS (clips under 0.6 s measured tiled), peak capped at 0.9.
Kept {len(man)} cuts from {utts} utterances, {len(speakers)} speakers. Caps: at most {CAP} per sound, {PER_SPK} per speaker per sound. v6 verifier score kept in the manifest; clips with v6_ver below {FLOOR} were dropped ({len(v6rej)}); {unscored} passing candidates were unscored.

## Per class
| class | candidates | passed checks | kept | v6 top1 = sound | v6 ok (10% thr) |
|---|---|---|---|---|---|
{crow}

## Per sound
""" + "\n".join(trs) + f"""

## Rejects per check (candidate counts; one candidate can fail several)
{json.dumps(dict(fails))}
Rejected before becoming candidates: {json.dumps(sk)}
Dropped by caps (ranked below the cap): {sum(capped.values())}.

## Mapping table (espeak en-gb-x-rp unit -> sound id)
""" + "\n".join(f"- {u} -> {C.SOUND_MAP[u][0]} ({'stop/affricate' if C.SOUND_MAP[u][1]=='s' else 'continuant/vowel'})" for u in C.SOUND_MAP) + """
- ɔː is split by spelling: words with aw, au, ough, all, alk, alt, alc, ald, alw, alm or starting al -> aw-au; else words with or, oar, oor, our, ore, ar -> r-or; other spellings skipped.
- ɑː -> r-ar for any spelling (same sound). ɐ and ə both -> schwa. British non-rhotic: r-vowels are the vowel itself (ɑː ɔː ɜː ɪə eə ʊə), the following linking r (ɹ) is a separate cons-r unit.
- Stops and affricates (label stop_cut_final / stop_cut_initial): only word-final before a pause with a detected burst, or word-initial after a pause, burst + aspiration only, 40 ms minimum.
- Skipped: qu, x, ng-k (composites), ɛː, other espeak units, any unit whose cut is under 90 ms (110 ms for vowels).
- Accent note: VCTK is mixed accents (American, Scottish, Irish, Indian, South African ...). Labels come from a British RP dictionary form, so for rhotic or non-RP speakers the vowel realised can differ from the label; the aligner confidence and v6 score are the only guards.
"""
open(OUT + "/REPORT.md", "w").write(rep); print(rep[:3000])
