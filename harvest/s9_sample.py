"""Step 9 (runs on the LOCAL machine): listening sample for the owner. Reads local harvest/manifest.jsonl, takes the 3 speakers with most clips,
up to 3 random clips per sound each, copies them from spark with scp, writes sample/index.html (plain table, Play buttons >= 44 px, visible focus).
usage: python3 s9_sample.py"""
import json, csv, os, random, subprocess, collections, html
os.chdir(os.path.dirname(os.path.abspath(__file__)))
M = [json.loads(l) for l in open("manifest.jsonl")]
big = [s for s, _ in collections.Counter(m["spk"] for m in M).most_common(3)]
ex = {r["sid"]: (r["ipa_uk"], r["example"]) for r in csv.DictReader(open("../inventory/en.tsv"), delimiter="\t")}
rnd = random.Random(7); os.makedirs("sample", exist_ok=True)
pick = collections.defaultdict(list)
for s in big:
    by = collections.defaultdict(list)
    for m in M:
        if m["spk"] == s: by[m["sid"]].append(m)
    for sid, ms in by.items(): pick[sid] += [(s, m) for m in rnd.sample(ms, min(3, len(ms)))]
for sid, lst in pick.items():
    for s, m in lst:
        dst = f"sample/{s}_{os.path.basename(m['path'])}"; m["_f"] = dst
        if not os.path.exists(dst): subprocess.run(["scp", "-q", f"spark:kamal/phonics-model/harvest/{m['path']}", dst], check=True)
rows = []
for sid, (ipa, word) in ex.items():
    cells = "".join(f'<button onclick="play(\'{html.escape(m["_f"])}\')">Play<span class="who"> {html.escape(s[-3:])}</span></button> ' for s, m in pick.get(sid, [])) or "<em>no clips yet</em>"
    rows.append(f"<tr><td><b>{html.escape(sid)}</b><br>should say /{html.escape(ipa)}/ as in {html.escape(word)}</td><td>{cells}</td></tr>")
open("sample/index.html", "w").write(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Listening sample</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;margin:24px;max-width:900px}}table{{border-collapse:collapse;width:100%}}td{{border-top:1px solid #ccc;padding:8px;vertical-align:top}}
button{{min-height:44px;min-width:44px;padding:6px 14px;margin:2px;font-size:16px;border:1px solid #333;border-radius:6px;background:#fff;cursor:pointer}}
button:focus-visible{{outline:3px solid #0050d0;outline-offset:2px}}.who{{color:#444;font-size:13px}}</style>
<h1>Listening sample</h1><p>Each row is one sound. Press Play and tell us if you hear the sound in the first column. Letters after Play are the last 3 characters of the voice id. These clips were picked by machines and nobody has listened to them yet.</p>
<table>{"".join(rows)}</table><audio id="a"></audio><script>function play(f){{var a=document.getElementById('a');a.src=f;a.play()}}</script>""")
print("sample clips:", sum(len(v) for v in pick.values()), "speakers:", big)
