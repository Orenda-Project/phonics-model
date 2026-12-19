"""Natural added-vowel check (2026-12-19).  python -I natural_av_check.py [MODEL ...]   (default v6 teacher_tf5 X1 + td5a/b/c if scored)
NAT_VOWEL / NAT_CLEAN are built ONLY from real T2 'pos' consonant clips (no spliced AV/SCHWA clip), labelled by the wav2vec2-espeak phone recogniser output
(t2/chk_phonrec_av2*.tsv written by chk_phonrec.py; we only read the phone strings of type 'pos' rows).  Thresholds = analyze_t2.run() calibration (p7 pool, base, G and S25 at x=0.10).
CI = 95% bootstrap over speakers (2000 resamples, same draws for every model, paired differences too).  Outputs: t2/natural_av_set.tsv, logs/natural_av_check.md"""
import os, sys, json, csv, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv[1:]; sys.argv = sys.argv[:1]
import analyze_t2 as A
V9, T = A.V9, A.T
names = argv or ["teacher_v6", "teacher_tf5", "X1"] + [n for n in ("td5a", "td5b", "td5c") if os.path.exists(f"{T}/preds/{n}__t2.npz") and os.path.exists(f"{T}/preds/{n}__p7.npz")]
SIDS = json.load(open(A.V7 + "/export/sids.json")); man = {r["id"]: r for r in csv.DictReader(open(T + "/T2_MANIFEST.tsv"), delimiter="\t")}
ids = [r["id"] for r in sorted(man.values(), key=lambda r: r["id"])]
assert len(ids) == A.M["t2"]["n"]; row_of = {i: k for k, i in enumerate(sorted(man))}   # T2 row order == manifest id order (t2_00000..)
# check row order against meta
assert all(SIDS[A.ASK2[k]] == man[i]['ask'] and A.TY2[k] == man[i]['type'] and A.SP2[k] == man[i]['spk'] and A.ST2[k] == man[i]['stratum'] for i, k in row_of.items())   # row order check
VOW = set("aeiouɐəɛɪʊɔɑæɜɨʌøyɒʉɚɤɯɵœ")
def isv(p): return any(c in VOW for c in p.replace("ː", "")) and not p.startswith(("j", "w"))
TG = {"stop-p": "p b", "stop-b": "p b", "stop-t": "t d ʈ ɖ", "stop-d": "t d ʈ ɖ", "stop-ck": "k ɡ g q", "stop-g": "k ɡ g q", "stop-j": "dʒ d͡ʒ ʤ tʃ ʒ", "digraph-ch": "tʃ t͡ʃ ʧ ʃ",
      "cons-w": "w ʋ", "cons-y": "j", "extra-qu": "k w", "extra-x": "k", "cons-f": "f v", "cons-s": "s z", "digraph-sh": "ʃ ɕ", "digraph-th-quiet": "θ f s", "cons-v": "v f",
      "cons-z": "z s", "digraph-th-voiced": "ð d z", "digraph-zh": "ʒ ʃ", "cons-h": "h ħ x", "cons-m": "m", "cons-n": "n ŋ", "digraph-ng": "ŋ n", "cons-l": "l ɫ", "cons-r": "ɹ r ɾ ɻ"}
def label(sound, ph):
    toks = ph.split(); tg = TG[sound].split(); k = next((i for i, t in enumerate(toks) if any(t.startswith(g) for g in tg)), None)
    anyv = any(isv(t) for t in toks)
    if k is None: return "NOTARGET_VOWEL" if anyv else "NOTARGET_NOVOWEL"
    return "NAT_VOWEL" if any(isv(t) for t in toks[k + 1:]) else "NAT_CLEAN"
rows = []   # (row index, id, stratum, spk, sound, group, phones)
for f in ("chk_phonrec_av2.tsv", "chk_phonrec_av2_t1c.tsv"):
    for l in open(f"{T}/{f}"):
        p = l.rstrip("\n").split("\t"); p += [""] * (4 - len(p)); i, ty, _, ph = p[:4]; m = man[i]
        if ty != "pos" or m["type"] != "pos" or m["correct"] != "1": continue
        if not (m["stratum"] == "chk" or (m["stratum"] == "t1c" and m["cond"] == "clean")): continue
        sound = m["ask"]
        if not sound.startswith(("stop", "cons", "digraph", "extra")): continue
        rows.append((row_of[i], i, m["stratum"], m["spk"], sound, label(sound, ph), ph))
cnt = collections.Counter((r[2], r[5]) for r in rows)
grp = {}   # final group per row index
for r in rows:
    k, i, st, spk, snd, g, ph = r
    if st == "chk":
        if g in ("NAT_VOWEL", "NAT_CLEAN"): grp[k] = g
    else:   # t1c clean: extra NAT_CLEAN = no vowel heard anywhere after the target (target may be unheard: isolated fricatives are often missed); strict = target heard too
        if g in ("NAT_CLEAN", "NOTARGET_NOVOWEL"): grp[k] = "NAT_CLEAN"
        if g == "NAT_CLEAN": grp[k] = "NAT_CLEAN_strict"
with open(f"{T}/natural_av_set.tsv", "w") as o:
    for r in rows: o.write("\t".join(map(str, r[:6])) + "\t" + ("%s" % grp.get(r[0], "excluded")) + "\n")
N = len(A.TY2); G = np.array([grp.get(k, "") for k in range(N)]); SP = A.SP2
VOWm = G == "NAT_VOWEL"; CLNm = np.isin(G, ["NAT_CLEAN", "NAT_CLEAN_strict"]); CLN_chk = CLNm & (A.ST2 == "chk"); CLN_t1 = CLNm & (A.ST2 == "t1c"); CLN_strict = (G == "NAT_CLEAN_strict") | ((G == "NAT_CLEAN") & (A.ST2 == "chk"))
sets = {"NAT_VOWEL": VOWm, "NAT_CLEAN": CLNm, "NAT_CLEAN_chk_only": CLN_chk, "NAT_CLEAN_strict": CLN_strict}
nspk = {k: len(set(SP[m])) for k, m in sets.items()}
rng = np.random.default_rng(11); B = 2000
def boot(ok, mask, extra=None):
    spk = sorted(set(SP[mask])); S = np.zeros((len(spk), 2)); sidx = {s: j for j, s in enumerate(spk)}
    for k in np.where(mask)[0]: S[sidx[SP[k]]] += (ok[k], 1)
    return S
def ci_from(S, draws):
    v = []
    for b in draws:
        s = S[b[:len(S)] % len(S)].sum(0) if False else S[b].sum(0); v.append(s[0] / s[1])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
res = {}
for name in names:
    teacher = name.startswith("teacher"); pool = A.Pool(["p7"], [A.score(name, "p7", [0], "mean")]); sc2 = A.score(name, "t2", [0], "mean")
    cond2 = np.where(pool.is_phone(A.T2["nf"].astype(float), A.T2["ro"].astype(float)), "phone", "clean"); res[name] = {}
    for meth, k0 in (("S25", 25.0), ("G", 0)):
        thr = pool.fit("G" if meth == "G" else "S", 0.10, k0=k0); ok = (sc2 >= thr(cond2, A.ASK2)).astype(float); m = A.metrics(ok > 0)
        res[name][meth] = {"ok": ok, "t2_av": m["wa_by_type"].get("AV"), "t2_schwa": m["wa_by_type"].get("SCHWA"), "t2_acc": m["acc"], "t2_wa": m["wa"]}
# shared bootstrap draws per set
def draws_for(mask):
    n = len(set(SP[mask])); return rng.integers(0, n, (B, n))
D = {k: draws_for(m) for k, m in sets.items()}
S_ = {}
out = ["# Natural added-vowel check (2026-12-19)", "",
       "Question: is teacher_tf5's drop in added-vowel (AV) wrong-accept a real skill, or did it learn the splice recipe that also built T2's AV clips?",
       "Set: REAL clips only (T2 'pos' consonant clips of held-out speakers; no spliced or constructed clip). Labels from the wav2vec2-espeak phone recogniser (phonrec10), run on the real waves by chk_phonrec.py.", "",
       "## Set sizes", "", "| group | clips | speakers |", "|---|---|---|"]
for k, m in sets.items(): out.append(f"| {k} | {int(m.sum())} | {nspk[k]} |")
out += ["", "Recogniser label counts (Chaski 'chk' = 147 correct consonant clips; T1c clean = 42 consonant clips): " + ", ".join(f"{a}/{b}: {c}" for (a, b), c in sorted(cnt.items())),
        "Rules: NAT_VOWEL = recogniser hears the target phone (voicing/near-phone variants allowed, see TG in the script) and a vowel phone after it (Chaski only). NAT_CLEAN = Chaski clips with the target and no vowel after it, plus T1c clean clips with no vowel heard at all (target may be missed, isolated fricatives often are; NAT_CLEAN_strict requires the target heard). Clips where the target was not heard but a vowel was are excluded from both.", ""]
for meth in ("S25", "G"):
    out += [f"## Accept % by model, thresholds {'S25 (shipped per-sound, k=25)' if meth == 'S25' else 'G (one global)'} calibrated at x=0.10 on the p7 pool", "",
            "| model | NAT_VOWEL accept (lower=better) | NAT_CLEAN accept (higher=better) | NAT_CLEAN chk-only | NAT_CLEAN strict | T2 AV WA | T2 SCHWA WA | T2 accept |", "|---|---|---|---|---|---|---|---|"]
    for name in names:
        ok = res[name][meth]["ok"]; cells = []
        for k in ("NAT_VOWEL", "NAT_CLEAN", "NAT_CLEAN_chk_only", "NAT_CLEAN_strict"):
            S = boot(ok, sets[k]); lo, hi = ci_from(S, D[k]); n_ = int(sets[k].sum()); p_ = ok[sets[k]].mean(); z = 1.96; wc = (p_ + z*z/(2*n_)) / (1 + z*z/n_); wh = z*np.sqrt(p_*(1-p_)/n_ + z*z/(4*n_*n_)) / (1 + z*z/n_)
            cells.append(f"{100*p_:.1f} [{100*lo:.1f}-{100*hi:.1f}]" + (f" (clip Wilson {100*(wc-wh):.0f}-{100*(wc+wh):.0f})" if "CLEAN" in k else ""))
        r = res[name][meth]; out.append(f"| {name} | " + " | ".join(cells) + f" | {100*r['t2_av']:.1f} | {100*r['t2_schwa']:.1f} | {100*r['t2_acc']:.1f} |")
    out.append("")
    base = "teacher_v6"
    for name in names:
        if name == base: continue
        dd = []
        for k in ("NAT_VOWEL", "NAT_CLEAN"):
            o1, o2 = res[base][meth]["ok"], res[name][meth]["ok"]; S1, S2 = boot(o1, sets[k]), boot(o2, sets[k]); v = []
            for b in D[k]: a = S1[b].sum(0); c = S2[b].sum(0); v.append(c[0] / c[1] - a[0] / a[1])
            d0 = o2[sets[k]].mean() - o1[sets[k]].mean(); dd.append(f"{k} {100*d0:+.1f} pts [{100*np.percentile(v,2.5):+.1f} to {100*np.percentile(v,97.5):+.1f}]")
        av = res[base][meth]["t2_av"]; av2 = res[name][meth]["t2_av"]; nv1 = res[base][meth]["ok"][VOWm].mean(); nv2 = res[name][meth]["ok"][VOWm].mean()
        out.append(f"- {name} minus {base}: " + "; ".join(dd) + f". T2-AV wrong-accept change {100*(av2-av):+.1f} pts (relative {100*(av2-av)/av:+.0f}%); NAT_VOWEL accept change {100*(nv2-nv1):+.1f} pts (relative {100*(nv2-nv1)/nv1:+.0f}%).")
    out.append("")
# per-sound-free verdict numbers
v6 = res["teacher_v6"]["S25"]; t5 = res["teacher_tf5"]["S25"]; v6g = res["teacher_v6"]["G"]; t5g = res["teacher_tf5"]["G"]
def rel(a, b): return (a - b) / a
out += ["## Verdict inputs", ""]
for meth, r6, r5 in (("S25", v6, t5), ("G", v6g, t5g)):
    nv6, nv5 = r6["ok"][VOWm].mean(), r5["ok"][VOWm].mean(); nc6, nc5 = r6["ok"][CLNm].mean(), r5["ok"][CLNm].mean()
    out.append(f"- {meth}: T2-AV relative reduction v6->tf5 {100*rel(r6['t2_av'], r5['t2_av']):.0f}%; NAT_VOWEL relative reduction {100*rel(nv6, nv5):.0f}% ({100*nv6:.1f} -> {100*nv5:.1f}); NAT_CLEAN accept {100*nc6:.1f} -> {100*nc5:.1f}.")
out += ["", "Caveats: (1) NAT_CLEAN is thin: the 147 Chaski clips are 95% vowel-final, so only 1 Chaski clip is recogniser-clean; the clean control is T1c clean (3 speakers, 30 clips), so speaker-bootstrap CIs for NAT_CLEAN are very wide (use the clip Wilson interval). (2) Labels come from one phone recogniser; Chaski clips are repeated-syllable recordings ('b a a b a'), the recogniser can hallucinate vowels. (3) Thresholds are calibrated on the p7 negatives (which include AV); T2 is not used for the S25/G thresholds. (4) td5a/b/c: scored only if t2_watch has produced t2 and p7 preds; none existed at run time."]
open(f"{V9}/logs/natural_av_check.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
