"""Round 2 step 7: counts for REPORT-r2.md from r2/manifest_r2.jsonl -> prints markdown tables (per sound per tier, speakers, weak sounds, licence table). usage: python r2_stats.py [--json OUT]"""
import os, sys, json, csv, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_queries import WEAK
ROOT = os.path.expanduser("~/kamal/phonics-model"); INV = [r["sid"] for r in csv.DictReader(open(f"{ROOT}/inventory/en.tsv"), delimiter="\t")]
rows = [json.loads(l) for l in open("r2/manifest_r2.jsonl")]
out = {}
def tab(sel):
    c = collections.defaultdict(list)
    for r in sel: c[r["sid"]].append(r)
    return c
tiers = {"cc": [r for r in rows if r["tier"] == "cc"], "research": [r for r in rows if r["tier"] == "research"]}
adult = {k: [r for r in v if r["age"] == "adult"] for k, v in tiers.items()}
allad = adult["cc"] + adult["research"]
L = ["| sound | weak | cc clips | cc spk | research clips | research spk | both: clips | both: speakers | grade A | 20+ clips and 8+ speakers |", "|---|---|---|---|---|---|---|---|---|---|"]
n20 = 0; nweak20 = 0; nsound = 0; per = {}
for sid in INV:
    cc = [r for r in adult["cc"] if r["sid"] == sid]; rs = [r for r in adult["research"] if r["sid"] == sid]; b = cc + rs
    spk = {r["spk"] for r in b}; ok = len(b) >= 20 and len(spk) >= 8; n20 += ok; nweak20 += ok and sid in WEAK; nsound += bool(b)
    per[sid] = dict(cc=len(cc), cc_spk=len({r["spk"] for r in cc}), research=len(rs), research_spk=len({r["spk"] for r in rs}), both=len(b), both_spk=len(spk), gradeA=sum(r["grade"] == "A" for r in b), ok=ok)
    L.append(f"| {sid} | {'yes' if sid in WEAK else ''} | {len(cc)} | {len({r['spk'] for r in cc})} | {len(rs)} | {len({r['spk'] for r in rs})} | {len(b)} | {len(spk)} | {per[sid]['gradeA']} | {'yes' if ok else ''} |")
print("\n".join(L)); print()
print(f"adult clips kept: {len(allad)} (cc {len(adult['cc'])}, research {len(adult['research'])}); child-flagged: {len(rows) - len(allad)}; sounds with at least one adult clip: {nsound} of 47; sounds with 20+ clips and 8+ speakers: {n20} (weak: {nweak20} of 18)")
print("speakers (adult):", len({r['spk'] for r in allad}), "cc speakers:", len({r['spk'] for r in adult['cc']}), "sources:", len({r['source'] for r in rows}), "cc sources:", len({r['source'] for r in tiers['cc']}))
print("by round:", dict(collections.Counter(r["round"] for r in rows)), "| grades:", dict(collections.Counter(r["grade"] for r in rows)), "| cues:", dict(collections.Counter("+".join(r["cues"]) for r in rows)))
print("licences:", dict(collections.Counter((r["tier"], r["license"][:45]) for r in rows)))
if "--json" in sys.argv: json.dump(dict(per_sound=per, n20=n20, weak20=nweak20), open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
