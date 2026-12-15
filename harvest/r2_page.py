"""Round 2 step 6: ONE self-contained ear-sample page (audio inlined as base64 mono mp3, no external files). For each of the 47 sounds: a known-good human reference first
(page_r9b/ref/<sid>.wav, the references of the speaker listening page), then up to 4 harvested clips (adults only, grade A first, speakers mixed), each with
Correct / Wrong / Letter name / Noisy and a comment. Saved in localStorage; 'Copy review as text' button. No channel or person names: speaker ids only.
usage (spark): python r2_page.py OUT.html"""
import os, sys, json, csv, base64, subprocess, tempfile, collections, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_queries import WEAK
FF = os.path.expanduser("~/kamal/bin/ffmpeg"); ROOT = os.path.expanduser("~/kamal/phonics-model")
INV = {r["sid"]: r for r in csv.DictReader(open(f"{ROOT}/inventory/en.tsv"), delimiter="\t")}
def mp3(path, tail=0.0):
    with tempfile.NamedTemporaryFile(suffix=".mp3") as t:
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "22050", "-b:a", "40k", t.name], check=True)
        return base64.b64encode(open(t.name, "rb").read()).decode()
rows = [json.loads(l) for l in open("r2/manifest_r2.jsonl")]
by = collections.defaultdict(list)
for r in rows:
    if r["age"] == "adult": by[r["sid"]].append(r)
def pick(sid, k=4):
    c = sorted(by[sid], key=lambda r: (r["grade"] != "A", -r["n_cues"], -r["v6_p"])); out, seen = [], collections.Counter()
    while c and len(out) < k:  # speakers mixed: take the best clip of the least-used speaker first
        c.sort(key=lambda r: (seen[r["spk"]], r["grade"] != "A", -r["n_cues"], -r["v6_p"])); r = c.pop(0); out.append(r); seen[r["spk"]] += 1
    return out
order = [s for s in WEAK] + [s for s in INV if s not in WEAK]
data = []; total = 0
for sid in order:
    ref = f"{ROOT}/page_r9b/ref/{sid}.wav"; i = INV[sid]
    item = dict(sid=sid, ipa=i["ipa_uk"], example=i["example"], weak=sid in WEAK, ref=mp3(ref) if os.path.exists(ref) else None, clips=[])
    for r in pick(sid):
        p = f"r2/clips_n18/{r['spk']}/{sid}/{r['clip']}.wav"
        item["clips"].append(dict(id=r["clip"], spk=r["spk"].replace("spk_", "S-"), a=mp3(p))); total += 1
    data.append(item)
HTML = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_page_template.html")).read().replace("/*DATA*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
out = sys.argv[1]; os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "w").write(HTML)
print("page", out, "%.1f MB" % (os.path.getsize(out) / 1e6), "clips", total, "sounds with clips", sum(1 for d in data if d["clips"]), "of", len(data))
