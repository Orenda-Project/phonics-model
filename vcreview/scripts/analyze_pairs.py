"""Aggregate vc_measure.py output (+ optional critic json) into tables. Usage: analyze_pairs.py measure.jsonl critic.json|- out_prefix
Drift score per clip (a ranking aid, NOT a verdict): mean of the parts that apply, each divided by its own 'big' value so 1.0 = clearly big:
  content   (dtw_self / dtw_other_median) / 0.6    (own source about as far as other sounds = 1.67 => big)
  duration  |log2(active dur conv / src)| / log2(1.5)
  length    only reported, not scored: lead/trail
  fricative |ln(COG conv/src)| / 0.3 ; |voiced frac change| / 0.4 ; HF3 share change / 0.25
  stop      burst loss (src burst rise - conv burst rise) clipped at 0 / 25 dB ; tail voiced increase / 0.4
  vowel     |ln(F1 residual)| and |ln(F2 residual)| / 0.15 (residual = conv/src after removing that model's median shift over all vowels)
"""
import sys, json, csv, os
import numpy as np
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
FRIC = {"cons-s", "cons-f", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh", "cons-h"}
VFRIC = {"cons-v", "cons-z", "digraph-th-voiced", "digraph-zh"}
INV = {r["sid"]: r["class"] for r in csv.DictReader(open(os.path.join(HERE, "..", "critic", "_repo", "inventory", "en.tsv") if os.path.exists(os.path.join(HERE, "..", "critic", "_repo")) else os.path.join(HERE, "..", "..", "inventory", "en.tsv"), encoding="utf-8"), delimiter="\t")}
STOPS = {s for s, c in INV.items() if c in ("stop", "stop_like")}
VOW = {s for s, c in INV.items() if c == "vowel"} | {"schwa"}

R = [json.loads(l) for l in open(sys.argv[1])]
CR = json.load(open(sys.argv[2])) if sys.argv[2] != "-" else {}
pre = sys.argv[3]


def med(x):
    x = [v for v in x if v is not None and not np.isnan(v)]
    return float(np.median(x)) if x else float("nan")


# vowel shift per (model) = median log ratio over vowel clips
shift = {}
for m in sorted({r["model"] for r in R}):
    f1 = [np.log(r["C"]["F1"] / r["S"]["F1"]) for r in R if r["model"] == m and r["sid"] in VOW and r["S"].get("F1") and r["C"].get("F1")]
    f2 = [np.log(r["C"]["F2"] / r["S"]["F2"]) for r in R if r["model"] == m and r["sid"] in VOW and r["S"].get("F2") and r["C"].get("F2")]
    shift[m] = (med(f1), med(f2))


def parts(r):
    S, C, sid = r["S"], r["C"], r["sid"]
    p = {}
    p["content"] = (r["dtw_self"] / r["dtw_other_median"]) / 0.6
    p["duration"] = abs(np.log2(C["dur20"] / S["dur20"])) / np.log2(1.5)
    if sid in FRIC:
        p["cog"] = abs(np.log(C["cog"] / S["cog"])) / 0.3
        p["voicing"] = abs(C["voiced"] - S["voiced"]) / 0.4
        p["hf3"] = abs(C["hf3"] - S["hf3"]) / 0.25
    if sid in STOPS:
        p["burst_loss"] = max(0, S["burst_rise"] - C["burst_rise"]) / 25
        p["tail_voiced"] = max(0, C["tail_voiced"] - S["tail_voiced"]) / 0.4
    if sid in VOW and S.get("F1") and C.get("F1") and S.get("F2") and C.get("F2"):
        s1, s2 = shift[r["model"]]
        p["F1"] = abs(np.log(C["F1"] / S["F1"]) - s1) / 0.15
        p["F2"] = abs(np.log(C["F2"] / S["F2"]) - s2) / 0.15
    return p


for r in R:
    r["parts"] = parts(r)
    r["drift"] = float(np.mean(list(r["parts"].values())))
    c = CR.get(r["id"])
    if c:
        r["crit"] = c

out = []
W = out.append
_pref = ["Seed-VC", "Seed-VC f0 44k", "Chatterbox VC"]
models = [m for m in _pref if any(r["model"] == m for r in R)] or sorted({r["model"] for r in R})
W("### Per-model summary (medians over clips)\n")
W("| measure | " + " | ".join(models) + " |\n|---|" + "---|" * len(models))
def row(name, fn, fmt="{:.2f}"):
    vals = []
    for m in models:
        X = [r for r in R if r["model"] == m]
        v = fn(X)
        vals.append(fmt.format(v) if not isinstance(v, str) else v)
    W(f"| {name} | " + " | ".join(vals) + " |")
row("clips", lambda X: str(len(X)))
row("loud part (within 20 dB of the peak), converted / source, median", lambda X: med([r["C"]["dur20"] / r["S"]["dur20"] for r in X]))
row("loud part ratio, 10th to 90th percentile", lambda X: f"{np.percentile([r['C']['dur20']/r['S']['dur20'] for r in X],10):.2f} to {np.percentile([r['C']['dur20']/r['S']['dur20'] for r in X],90):.2f}")
row("clips whose loud part is longer by more than 25 percent", lambda X: f"{sum(r['C']['dur20']/r['S']['dur20']>1.25 for r in X)}")
row("clips whose loud part is shorter by more than 25 percent", lambda X: f"{sum(r['C']['dur20']/r['S']['dur20']<0.75 for r in X)}")
row("with the gates' 35 dB rule (adds quiet pre/post noise), converted / source", lambda X: med([r["C"]["dur35"] / r["S"]["dur35"] for r in X]))
row("quiet floor, dB below peak (10th percentile of frames): source", lambda X: med([r["S"]["floor_db"] for r in X]), "{:.0f}")
row("quiet floor, dB below peak: converted", lambda X: med([r["C"]["floor_db"] for r in X]), "{:.0f}")
if med([r["S"]["head_db"] for r in R]) < -100:  # only meaningful when the source starts with digital silence (the owner pairs); trial clips are cut tight
    row("start artifact: loudest level in the first 100 ms, dB re peak, source", lambda X: med([r["S"]["head_db"] for r in X]), "{:.0f}")
    row("start artifact: converted (median)", lambda X: med([r["C"]["head_db"] for r in X]), "{:.0f}")
    row("converted clips whose first 100 ms is louder than -40 dB re peak", lambda X: f"{sum(r['C']['head_db']>-40 for r in X)} of {len(X)}")
    row("converted clips whose first 100 ms is louder than -25 dB re peak", lambda X: f"{sum(r['C']['head_db']>-25 for r in X)} of {len(X)}")
row("source lead silence s (35 dB rule; input had a 0.15 s pad)", lambda X: med([r["S"]["lead35"] for r in X]), "{:.3f}")
row("converted lead silence s (35 dB rule)", lambda X: med([r["C"]["lead35"] for r in X]), "{:.3f}")
row("source trail silence s", lambda X: med([r["S"]["trail35"] for r in X]), "{:.3f}")
row("converted trail silence s", lambda X: med([r["C"]["trail35"] for r in X]), "{:.3f}")
row("DTW distance own source (phoneme posteriors)", lambda X: med([r["dtw_self"] for r in X]), "{:.4f}")
row("DTW distance to sources of other sounds (median)", lambda X: med([r["dtw_other_median"] for r in X]), "{:.4f}")
row("ratio own / other (0 = same, 1 = as far as another sound)", lambda X: med([r["dtw_self"] / r["dtw_other_median"] for r in X]))
row("own source is the closest of all sources (rank 1)", lambda X: f"{sum(r['dtw_rank']==1 for r in X)} of {len(X)}")
row("own source in the closest 5", lambda X: f"{sum(r['dtw_rank']<=5 for r in X)} of {len(X)}")
row("Jensen-Shannon, phones heard: own source", lambda X: med([r["js_self"] for r in X]), "{:.3f}")
row("Jensen-Shannon, phones heard: other sounds", lambda X: med([r["js_other_median"] for r in X]), "{:.3f}")
row("mean drift score (higher = more drift; see formula)", lambda X: float(np.mean([r["drift"] for r in X])))
if CR:
    row("critic p(intended), source", lambda X: float(np.mean([r["crit"]["src"]["p"] for r in X if r.get("crit") and r["crit"]["src"]["p"] is not None])), "{:.3f}")
    row("critic p(intended), converted", lambda X: float(np.mean([r["crit"]["conv"]["p"] for r in X if r.get("crit") and r["crit"]["conv"]["p"] is not None])), "{:.3f}")
    row("critic top-1 correct, source", lambda X: "{:.0%}".format(np.mean([r["crit"]["src"]["top1"] == r["sid"] for r in X if r.get("crit") and r["crit"]["src"]["in_model"]])))
    row("critic top-1 correct, converted", lambda X: "{:.0%}".format(np.mean([r["crit"]["conv"]["top1"] == r["sid"] for r in X if r.get("crit") and r["crit"]["conv"]["in_model"]])))
    row("critic: clips scored (sound known to the critic)", lambda X: str(sum(1 for r in X if r.get("crit") and r["crit"]["src"]["in_model"])))

W("\n### Fricatives (s, f, sh, th, v, z, zh, th-voiced, h): source -> converted, medians\n")
W("| model | n | COG Hz src | COG Hz conv | HF>3k share src | conv | voiced frac src | conv | voiced sounds (v z zh th-v) conv voiced < 0.5 | voiced sounds: HF>3k share up by > 0.15 (more hiss) | unvoiced sounds (s f sh th h): conv voiced > 0.5 |\n|---|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    X = [r for r in R if r["model"] == m and r["sid"] in FRIC]
    V = [r for r in X if r["sid"] in VFRIC]; U = [r for r in X if r["sid"] not in VFRIC]
    W(f"| {m} | {len(X)} | {med([r['S']['cog'] for r in X]):.0f} | {med([r['C']['cog'] for r in X]):.0f} | {med([r['S']['hf3'] for r in X]):.2f} | {med([r['C']['hf3'] for r in X]):.2f} | {med([r['S']['voiced'] for r in X]):.2f} | {med([r['C']['voiced'] for r in X]):.2f} | {sum(r['C']['voiced']<0.5 for r in V)} of {len(V)} (src: {sum(r['S']['voiced']<0.5 for r in V)}) | {sum(r['C']['hf3']-r['S']['hf3']>0.15 for r in V)} of {len(V)} | {sum(r['C']['voiced']>0.5 for r in U)} of {len(U)} (src: {sum(r['S']['voiced']>0.5 for r in U)}) |")
W("\n### Sound v and z, every clip (src -> conv)\n")
W("| clip | model | voiced frac | HF>3k share | COG Hz | tail HF>3k | loud part s |\n|---|---|---|---|---|---|---|")
for r in sorted([r for r in R if r["sid"] in ("cons-v", "cons-z")], key=lambda r: (r["sid"], r["id"])):
    S, C = r["S"], r["C"]
    W(f"| {r['id']} | {r['model']} | {S['voiced']:.2f} -> {C['voiced']:.2f} | {S['hf3']:.2f} -> {C['hf3']:.2f} | {S['cog']:.0f} -> {C['cog']:.0f} | {S['tail_hf3']:.2f} -> {C['tail_hf3']:.2f} | {S['dur20']:.2f} -> {C['dur20']:.2f} |")

W("\n### Stops and stop-like (p b t d k g j ch w y qu x): source -> converted\n")
W("| model | n | burst rise dB src | conv | bursts present (>= 15 dB) src | conv | release s src | conv | vowel tail (voiced share of last 30%) src | conv | loud part s src | conv |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    X = [r for r in R if r["model"] == m and r["sid"] in STOPS]
    W(f"| {m} | {len(X)} | {med([r['S']['burst_rise'] for r in X]):.0f} | {med([r['C']['burst_rise'] for r in X]):.0f} | {sum(r['S']['burst_rise']>=15 for r in X)} | {sum(r['C']['burst_rise']>=15 for r in X)} | {med([r['S']['release_s'] for r in X]):.2f} | {med([r['C']['release_s'] for r in X]):.2f} | {med([r['S']['tail_voiced'] for r in X]):.2f} | {med([r['C']['tail_voiced'] for r in X]):.2f} | {med([r['S']['dur20'] for r in X]):.2f} | {med([r['C']['dur20'] for r in X]):.2f} |")
W("\n(burst rise is the biggest 20 ms jump of the 5 ms energy curve; a continuous sound such as w or y can read high because of the lead-in from silence, so compare src with conv, not with the 15 dB rule.)")

W("\n### Vowels: F1 / F2 at the midpoint (Hz, medians), and the shift beyond the model's own median shift\n")
W("| model | n | F1 src | F1 conv | F2 src | F2 conv | median shift F1 (ratio) | median shift F2 | vowel clips with a residual above 15 percent in F1 or F2 |\n|---|---|---|---|---|---|---|---|---|")
for m in models:
    X = [r for r in R if r["model"] == m and r["sid"] in VOW and r["S"].get("F1") and r["C"].get("F1")]
    s1, s2 = shift[m]
    bad = sum(1 for r in X if abs(np.log(r["C"]["F1"] / r["S"]["F1"]) - s1) > 0.15 or abs(np.log(r["C"]["F2"] / r["S"]["F2"]) - s2) > 0.15)
    W(f"| {m} | {len(X)} | {med([r['S']['F1'] for r in X]):.0f} | {med([r['C']['F1'] for r in X]):.0f} | {med([r['S']['F2'] for r in X]):.0f} | {med([r['C']['F2'] for r in X]):.0f} | {np.exp(s1):.2f} | {np.exp(s2):.2f} | {bad} of {len(X)} |")

W("\n### Fricatives, one row per sound and origin: COG Hz / HF>3k share / voiced fraction, source then converted (Seed-VC | Seed-VC f0 | Chatterbox)\n")
W("| sound | origin | source | Seed-VC | Seed-VC f0 44k | Chatterbox VC |\n|---|---|---|---|---|---|")
for sid in ["cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh"]:
    for origin in ("human", "rc"):
        X = {r["model"]: r for r in R if r["sid"] == sid and r["origin"] == origin}
        if len(X) == 3 and set(X) == set(_pref):
            f = lambda c: f"{c['cog']:.0f} / {c['hf3']:.2f} / {c['voiced']:.2f}"
            W(f"| {sid} | {origin} | {f(X['Seed-VC']['S'])} | {f(X['Seed-VC']['C'])} | {f(X['Seed-VC f0 44k']['C'])} | {f(X['Chatterbox VC']['C'])} |")

# vowel identity by formants: after removing the model's global shift, is the nearest SOURCE vowel its own?
W("\n### Vowel identity by formants (F1, F2 after removing the model's median shift): is the nearest source vowel the converted clip's own sound?\n")
W("| model | vowel clips | nearest source vowel is own sound | mean log distance to own source | mean log distance to nearest other-sound source |\n|---|---|---|---|---|")
for m in models:
    X = [r for r in R if r["model"] == m and r["sid"] in VOW and r["S"].get("F1") and r["C"].get("F1")]
    allsrc = {(r["id"].split("__")[0]): r for r in X}
    s1, s2 = shift[m]; ok = 0; dself = []; doth = []
    for r in X:
        c = np.array([np.log(r["C"]["F1"]) - s1, np.log(r["C"]["F2"]) - s2])
        d = {k: float(np.linalg.norm(c - np.array([np.log(v["S"]["F1"]), np.log(v["S"]["F2"])]))) for k, v in allsrc.items()}
        own = r["id"].split("__")[0]
        oth = [dv for k, dv in d.items() if allsrc[k]["sid"] != r["sid"]]
        ok += d[own] < min(oth); dself.append(d[own]); doth.append(min(oth))
    W(f"| {m} | {len(X)} | {ok} of {len(X)} | {np.mean(dself):.2f} | {np.mean(doth):.2f} |")

# per sound worst
W("\n### Per sound: mean drift over the 6 takes (human + course, 3 models), worst 15, and the best 5\n")
bys = defaultdict(list)
for r in R:
    bys[r["sid"]].append(r)
rows = []
for sid, X in bys.items():
    rows.append((sid, float(np.mean([r["drift"] for r in X])), len(X), med([r["C"]["dur20"] / r["S"]["dur20"] for r in X]), med([r["dtw_self"] / r["dtw_other_median"] for r in X]),
                 max(X, key=lambda r: r["drift"])["id"]))
rows.sort(key=lambda t: -t[1])
W("| sound | mean drift | takes | loud-part dur ratio median | content ratio median | worst take |\n|---|---|---|---|---|---|")
for t in rows[:15] + [("...", 0, 0, 0, 0, "")] + rows[-5:]:
    if t[0] == "...":
        W("| ... | | | | | |")
    else:
        W(f"| {t[0]} | {t[1]:.2f} | {t[2]} | {t[3]:.2f} | {t[4]:.2f} | {t[5]} |")

W("\n### Listen to these first: the 30 takes with the largest drift score (all models)\n")
W("| rank | take id (studio) | file | sound | drift | loud-part duration x | content ratio | biggest part | critic p(src) -> p(conv) |\n|---|---|---|---|---|---|---|---|---|")
for i, r in enumerate(sorted(R, key=lambda r: -r["drift"])[:30], 1):
    top = max(r["parts"].items(), key=lambda kv: kv[1])
    cp = f"{r['crit']['src']['p']:.2f} -> {r['crit']['conv']['p']:.2f}" if r.get("crit") and r["crit"]["src"]["p"] is not None else "n/a"
    W(f"| {i} | {r['take']} | {r['id']} | {r['sid']} | {r['drift']:.2f} | {r['C']['dur20']/r['S']['dur20']:.2f} | {r['dtw_self']/r['dtw_other_median']:.2f} | {top[0]} {top[1]:.1f} | {cp} |")

W("\n### Phone strings heard by the phoneme recogniser (greedy), the 12 sounds for the listening page\n")
W("| sound | origin | source | Seed-VC | Seed-VC f0 | Chatterbox VC |\n|---|---|---|---|---|---|")
for sid in ["cons-s", "cons-f", "cons-v", "cons-z", "cons-h", "cons-l", "cons-r", "cons-n", "stop-j", "digraph-ch", "digraph-th-quiet", "short-a"]:
    for origin in ("human", "rc"):
        X = {r["model"]: r for r in R if r["sid"] == sid and r["origin"] == origin}
        if len(X) == 3 and set(X) == set(_pref):
            W(f"| {sid} | {origin} | {X['Seed-VC']['dec_src'] or '-'} | {X['Seed-VC']['dec_conv'] or '-'} | {X['Seed-VC f0 44k']['dec_conv'] or '-'} | {X['Chatterbox VC']['dec_conv'] or '-'} |")
open(pre + "_tables.md", "w").write("\n".join(out) + "\n")
json.dump([{k: v for k, v in r.items()} for r in R], open(pre + "_all.json", "w"))
print("\n".join(out))
