"""Markdown tables for RESULTS.md (spark, .venv-a). usage: final_tables.py label=scores.jsonl:row [...]  --q label=quality.jsonl:row [...]
Listener tables: all 47 sounds and the 7 stops (p b t d ck g j), plus ch; real reference = crosstest real_T1 (102 unseen real clips; 17 stop clips)."""
import sys, json, numpy as np, collections
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j"]; CH = ["digraph-ch"]
def rd(f, row): return [r for r in map(json.loads, open(f)) if r["row"] == row]
args = sys.argv[1:]; qi = args.index("--q") if "--q" in args else len(args); S = args[:qi]; Q = args[qi + 1:]
def stat(L):
    if not L: return ("-",) * 3
    t = np.mean([r["v4_top3"][0][0] == r["sid"] for r in L]); p = np.mean([r["v4_p_intended"] for r in L]); a = np.mean([r["v4_p_intended"] > 0.222 for r in L]); return f"{t*100:.0f}%", f"{p:.2f}", f"{a*100:.0f}%"
rows = [("real clips (T1, unseen)", rd("../crosstest/scores.jsonl", "real_T1"))]
for a in S:
    lab, rest = a.split("=", 1); f, row = rest.split(":"); rows.append((lab, rd(f, row)))
print("| row | all 47: top-1 | mean p | accept@10% | stops p b t d ck g j: top-1 | mean p | accept | ch: top-1 |\n|---|---|---|---|---|---|---|---|")
for lab, L in rows:
    A = stat(L); T = stat([r for r in L if r["sid"] in STOPS]); C = stat([r for r in L if r["sid"] in CH]); print(f"| {lab} | {A[0]} | {A[1]} | {A[2]} | {T[0]} | {T[1]} | {T[2]} | {C[0]} |")
print("\nper stop, mean p(intended) (one clip per row and sound; real = T1 mean)\n\n| row | " + " | ".join(s[5:] for s in STOPS + CH) + " |\n|---|" + "---|" * 8)
for lab, L in rows:
    print(f"| {lab} | " + " | ".join(f"{np.mean([r['v4_p_intended'] for r in L if r['sid']==s]):.2f}" if any(r['sid']==s for r in L) else "-" for s in STOPS + CH) + " |")
if Q:
    print("\nquality (mean over clips; floor and hiss in dB re the clip's active level, lower = cleaner; naturalness = UTMOS22 1-5)\n\n| row | n | naturalness | noise floor dB | edge level dB | hiss dB | HNR dB | 4-8k vs 0-4k dB |\n|---|---|---|---|---|---|---|---|")
    for a in Q:
        lab, rest = a.split("=", 1); f, row = rest.split(":"); L = rd(f, row); m = lambda k: np.nanmean([r[k] for r in L])
        print(f"| {lab} | {len(L)} | {m('utmos'):.2f} | {m('floor_db'):.0f} | {m('edge_db'):.0f} | {m('hiss_db'):.0f} | {m('hnr'):.1f} | {m('h4'):.1f} |")
