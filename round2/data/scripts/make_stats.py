"""Round 2 Task A: STATS.md and the per-cell CSV from manifest.jsonl + negatives.jsonl (+ listener/splits.json). Local, text only.
   python make_stats.py"""
import json, os, csv, collections
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.abspath(os.path.join(HERE, ".."))
R = [json.loads(l) for l in open(os.path.join(D, "manifest.jsonl"))]
N = [json.loads(l) for l in open(os.path.join(D, "negatives.jsonl"))]
SP = json.load(open(os.path.join(D, "..", "listener", "splits.json")))["items"]
INV = [l.split("\t")[0] for l in open(os.path.join(D, "..", "..", "inventory", "en.tsv")).read().splitlines()[1:]]
real = [r for r in R if r["kind"] == "real"]; conv = [r for r in R if r["kind"] == "converted"]
L = []
w = L.append
w("# Round 2 dataset: unified manifest (Task A)\n")
w("Built 2026-12-11. All rows are tier=research (internal only). Audio lives on spark in `~/kamal/phonics-model/round2/data/clips/` (22.05 kHz mono 16-bit) and is never in git. "
  "Rows derived from the reference course (ReadingCraft, field `restricted=readingcraft`) are internal only: no page, no git audio. "
  "**Nobody has listened to anything in this task.** The owner listened (in another session) to the Phonics Studio takes and said they are correct; that is his ear, not a check here.\n")
w("Files: `manifest.jsonl` (%d rows: real and converted), `negatives.jsonl` (%d rows), `build_log.json`, `stats_cells.csv` (every sound x kind x method x voice cell), `scripts/`. Same text files are on spark in `round2/data/`.\n" % (len(R), len(N)))
w("## 1. What is in the manifest\n")
w("| kind | method | voice | clips | where it comes from |\n|---|---|---|---|---|")
c = collections.Counter((r["kind"], r["method"], r["voice"], r["batch"]) for r in R)
real_c = collections.Counter(r["voice"] for r in real)
desc = {"studio": "Phonics Studio build, takes the owner approved (n 351-505)", "round1": "round 1 training clips (Seed-VC, cropped to source length, 24 of 268 dropped by its own filter)"}
for (k, m, v, b), n in sorted(c.items(), key=lambda x: (x[0][0] != "real", x[0][1], x[0][3], x[0][2])):
    if k == "real":
        src = {"rd_t001": "human teacher takes (23 sounds)", "rd_r001": "reference course (46 sounds)"}.get(v, "website speaker")
        w(f"| real | none | {v} | {n} | {src} |")
    else:
        w(f"| converted | {m} | {v} | {n} | {desc[b]} |")
w(f"\nTotals: **{len(real)} real, {len(conv)} converted** ({sum(1 for r in conv if r['batch']=='studio')} studio takes, {sum(1 for r in conv if r['batch']=='round1')} round 1), **{len(R)} in the manifest**, plus {len(N)} negatives.\n")
bym = collections.Counter(r["method"] for r in conv)
w("Converted by method: " + ", ".join(f"{m} {n}" for m, n in sorted(bym.items())) + ".  By voice: " + ", ".join(f"{v} {n}" for v, n in sorted(collections.Counter(r['voice'] for r in conv).items())) + ".\n")
w("Voice labels: alice = British woman (ElevenLabs reference), emma = British woman (Kokoro bf_emma), heart = American woman (Kokoro af_heart), bella = higher voice used as the child-friendly one (Kokoro af_bella), george = British man (Kokoro bm_george). These are adult voices; the higher voice is not a child.\n")
w("Fields per row: `id, path, sid, ipa, kind, method, voice, source_clip_id, src_group, src_speaker, source_collection, accent, duration, drift, flags, n_drift_flags, tier, restricted, batch` (+ `source_owner_cut`, `source_match_ncc`, `studio_take`, `upstream_flags` where they apply). "
  "`source_clip_id` is the real clip a converted clip came from (a real clip is its own source); for 2 of the owner's teacher cuts (short-e, stop-p) the cut did not match any refdata take well, so the id is `owner_cut/<name>` and only `src_group` (speaker:sound) is reliable. `src_group` is what the split uses. Accent of a converted clip is the accent of the target voice.\n")
w("Note on the source clip of a studio take: the owner cut his own source clips (`vc-phon/srcwav`, 23 teacher sounds, 45 course sounds), which differ a little from the refdata cuts. Drift is measured against his cut (the exact input of the converters); the id points to the matching refdata take.\n")
# ---------- per-sound table ----------
cells = collections.Counter()
for r in R:
    cells[(r["sid"], r["kind"], r["method"], r["voice"])] += 1
with open(os.path.join(D, "stats_cells.csv"), "w", newline="") as f:
    cw = csv.writer(f); cw.writerow(["sid", "kind", "method", "voice", "clips"])
    for k in sorted(cells): cw.writerow(list(k) + [cells[k]])
w("## 2. Clips per sound\n")
w("Columns: real clips from the teacher (T), reference course (C), websites (W, speakers in brackets); converted clips from the studio build by method (seed = Seed-VC, f0 = Seed-VC f0, cb = Chatterbox VC, pr = Praat, kn = kNN-VC, ov = OpenVoice, cs = CosyVoice3) and from round 1 (r1); negatives (letter name, added vowel, Jugnu, near miss).\n")
w("| sound | T | C | W (spk) | seed | f0 | cb | pr | kn | ov | cs | r1 | neg: letter/vowel/jugnu/near |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
negc = collections.Counter((n["intended_sid"], n["neg_type"]) for n in N)
nearc = collections.Counter(n["intended_sid"] for n in N if n["neg_type"] == "near_miss")
per = {}
for s in INV:
    rr = [r for r in real if r["sid"] == s]; cc = [r for r in conv if r["sid"] == s]
    t = sum(r["src_speaker"] == "rd_t001" for r in rr); cr = sum(r["src_speaker"] == "rd_r001" for r in rr)
    wr = [r for r in rr if r["src_speaker"].startswith("wh_")]
    m = collections.Counter(r["method"] for r in cc if r["batch"] == "studio")
    r1 = sum(r["batch"] == "round1" for r in cc)
    per[s] = dict(t=t, c=cr, w=len(wr), wspk=len({r["src_speaker"] for r in wr}), real=len(rr), conv=len(cc), studio=sum(m.values()), r1=r1)
    w(f"| {s} | {t} | {cr} | {len(wr)} ({per[s]['wspk']}) | {m['seedvc']} | {m['seedvc_f0']} | {m['chatterbox_vc']} | {m['praat']} | {m['knnvc']} | {m['openvoice']} | {m['cosyvoice_vc']} | {r1} | {negc[(s,'letter_name')]}/{negc[(s,'added_vowel')]}/{negc[(s,'jugnu_known_wrong')]}/{nearc[s]} |")
w("\nPer sound x kind x method x voice: `stats_cells.csv` (long format).\n")
# ---------- thin sounds ----------
w("## 3. Thin sounds\n")
noT = [s for s in INV if per[s]["t"] == 0]
w(f"- **No human-teacher take ({len(noT)} sounds):** {', '.join(noT)}. Every teacher-derived converted clip (voice conversion of the teacher) exists only for the other {47-len(noT)} sounds.")
onlyRC = [s for s in INV if per[s]["studio"] > 0 and per[s]["t"] == 0]
w(f"- **Studio-converted clips exist only from the reference course ({len(onlyRC)} sounds, internal use only):** {', '.join(onlyRC)}. For these the 8 studio methods x voices come from ONE recording of ONE voice.")
noconv = [s for s in INV if per[s]["studio"] == 0]
w(f"- **No studio-converted clip at all:** {', '.join(noconv) if noconv else 'none'} (aw-au has no reference-course clip).")
few = [s for s in INV if per[s]["real"] <= 3]
w(f"- **3 or fewer real clips in total:** {', '.join(f'{s} ({per[s]['real']})' for s in few)}.")
sp3 = sorted(INV, key=lambda s: len({r['src_speaker'] for r in real if r['sid'] == s}))[:10]
w("- **Fewest distinct real speakers (collection speaker labels):** " + ", ".join(f"{s} ({len({r['src_speaker'] for r in real if r['sid'] == s})})" for s in sp3) + ".")
w("- Only 5 target voices and 2 families of source (teacher, course) plus 12 website speaker labels. Only adult voices. The converted \"higher\" voice is not a child.\n")
# ---------- drift ----------
w("## 4. Measured drift vs the source (flags, nothing deleted)\n")
w("Same measures as `vcreview/scripts/vc_measure.py` (loud part = frames within 20 dB of the peak): voiced-frame fraction (Praat pitch), spectral centre of gravity (COG), share of power above 3 kHz, loud-part duration ratio, burst rise. Rules (from `vcreview/REPORT.md` section 3, item 3, and section 1.4/1.5): "
  "**lost_voicing** (v, z, zh, voiced th: converted voiced fraction under 0.5 or down by more than 0.4); **gained_hiss** (the same sounds: share above 3 kHz up by more than 0.15); **lost_hiss** (s, sh, f, quiet th, h: COG ratio under 0.5 or share above 3 kHz down by more than 0.3); "
  "**gained_voicing** (voiceless fricatives: voiced fraction up by more than 0.4); **cog_shift** (COG ratio over 1.5); **stop_longer** (stops and ch/j: loud part over 1.25 times the source); **longer** / **shorter** (any other sound: ratio over 1.25 or under 0.75); "
  "**burst_weak** (stops: source burst at least 15 dB, converted under 8 dB; the burst measure is noisy and Praat, kNN-VC and OpenVoice outputs sit near 10 to 13 dB, so the threshold is strict); **chatterbox_on_fricative** (Chatterbox VC on a voiceless fricative: known to turn s into a buzz); "
  "**click_cut** is information, not a drift flag (the first 0.13 s of Seed-VC takes was cut, 92 clips).\n")
flagged = [r for r in conv if r["n_drift_flags"] > 0]
w(f"**{len(flagged)} of {len(conv)} converted clips carry at least one drift flag** ({100*len(flagged)/len(conv):.0f} percent). Many measures are noisy on 0.2 to 1 s clips, so a flag means \"look or down-weight\", not \"wrong\".\n")
fl = collections.defaultdict(collections.Counter)
for r in conv:
    for f in r["flags"]:
        if f != "click_cut": fl[r["method"]][f] += 1
allf = sorted({f for m in fl.values() for f in m})
w("| method | clips | flagged | " + " | ".join(allf) + " |\n|---|---|---|" + "---|" * len(allf))
for m in sorted(bym):
    cm = [r for r in conv if r["method"] == m]
    w(f"| {m} | {len(cm)} | {sum(r['n_drift_flags']>0 for r in cm)} | " + " | ".join(str(fl[m][f]) for f in allf) + " |")
w("\nBy batch: " + ", ".join(f"{b} {sum(r['n_drift_flags']>0 for r in conv if r['batch']==b)} of {sum(r['batch']==b for r in conv)}" for b in ("studio", "round1")) + ".\n")
crit = ["cons-v", "cons-z", "digraph-zh", "digraph-th-voiced", "cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h"]
w("Voiced and voiceless fricatives (the sounds the rules were made for): flagged / total converted clips per sound\n")
w("| sound | clips | flagged | flags seen |\n|---|---|---|---|")
for s in crit:
    cs = [r for r in conv if r["sid"] == s]
    fc = collections.Counter(f for r in cs for f in r["flags"] if f != "click_cut")
    w(f"| {s} | {len(cs)} | {sum(r['n_drift_flags']>0 for r in cs)} | " + ", ".join(f"{k} {v}" for k, v in fc.items()) + " |")
stops = [r for r in conv if r["sid"] in ("stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch")]
w(f"\nStops and ch/j: {sum('stop_longer' in r['flags'] for r in stops)} of {len(stops)} converted clips have a loud part over 1.25 times the source.\n")
# ---------- negatives ----------
w("## 5. Negatives list (for the listener)\n")
w("`negatives.jsonl`: each row has `intended_sid` (the sound the listener is told was asked), `neg_type`, `why`, and for near-miss `true_sid` and `source_clip_id`.\n")
w("| type | rows | how made | why wrong |\n|---|---|---|---|")
nt = collections.Counter(n["neg_type"] for n in N)
w(f"| jugnu_known_wrong | {nt['jugnu_known_wrong']} | the 23 Jugnu TTS letter sounds | by our reading 17 of 23 have a schwa tail or are too long; the set is called wrong, not every clip |")
w(f"| letter_name | {nt['letter_name']} | untuned Piper (en_GB alba medium, `.venv-piper`) says the letter NAME as a word (\"bee\", \"eff\", \"ay\"), 26 letters x 6 voice-setting variants | letter name instead of the sound; for a, e, i, o, u the name is the long vowel, wrong for the short sound |")
w(f"| added_vowel | {nt['added_vowel']} | untuned Piper says \"buh puh tuh duh kuh guh juh chuh\" as text, 6 variants each | stop with a vowel added |")
w(f"| near_miss | {nt['near_miss']} | a real clip of X presented as intended Y for f/th, v/voiced th, s/z, m/n, short e/short i, b/p, d/t, g/k (both directions) | it is a different sound |")
w("\nThe Piper clips were made by text, not checked by ear: espeak may read \"ay\", \"el\" or \"you\" in an unexpected way. Splits of the negatives are by intended sound (see `listener/splits.json`): about half of the sounds are held out as T3.\n")
w("## 6. Split summary (`listener/splits.json`)\n")
rc = collections.Counter(SP[r["id"]]["role"] + ("/" + r["kind"]) for r in R)
w("| role | meaning | real | converted |\n|---|---|---|---|")
for role, m in [("train", "used for training and cross-validation"), ("T1", "real clips of 3 held-out website speakers"), ("excl_T1src", "converted from the T1 speakers' clips: never trained on"),
                ("T2", "real teacher takes of 5 sounds (stop-d, cons-f, cons-m, short-i, stop-ck)"), ("T2conv", "everything converted from those takes")]:
    w(f"| {role} | {m} | {rc[role+'/real']} | {rc[role+'/converted']} |")
nr = collections.Counter(SP[n["id"]]["role"] for n in N)
w(f"\nNegatives: " + ", ".join(f"{k} {v}" for k, v in sorted(nr.items())) + " (T3 = held-out half, calib = near-miss from training speakers used only to set thresholds, val = validation negatives).\n")
w("## 7. Limits (all of them)\n")
for t in ["Nobody listened to any clip in this task. The owner's approval of the studio takes is the only ear that has heard them; I did not check it.",
          "Only adult voices. The \"higher\" converted voice (af_bella) is not a child; converted voices are not children. No real child recording exists in this set.",
          "Converted clips copy the source's timing and pronunciation: they add voice variety and no pronunciation variety. There are 2 real source families (teacher, reference course) behind all studio takes.",
          "The reference course clips and everything derived from them are internal only; the course mapping `u-long` to long-oo is unverified.",
          "Website labels follow different phoneme sets (see `webharvest/REPORT.md`); the owner listened to a 92-clip sample of them and approved, not to all 227.",
          "Drift flags rest on noisy measures at 0.2 to 1 s; some flags are fair clips, some bad clips carry none. Round 1 clips were already filtered by round 1's own drift rule, so they are flagged less often.",
          "FreeVC, RVC and Vevo takes exist on spark (`vc-zoo/out`) but are not in the Phonics Studio build and were not included.",
          "Speaker labels are labels: the website sources assume one voice per source; `wh_w005` may be several people. The `wh_r001` label is Read Naturally (round 1's own label), different from `rd_r001` (reference course)."]:
    w("- " + t)
open(os.path.join(D, "STATS.md"), "w").write("\n".join(L) + "\n")
print("ok", len(flagged), len(conv))
