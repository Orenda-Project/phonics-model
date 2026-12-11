"""Build round1 manifests on spark (run in .venv-a).
all_real.jsonl: webharvest (227) + refdata main (88), unique speaker labels, absolute paths.
val.jsonl: one held-out clip per sound (webharvest only), never trained on, never converted for training.
train_src.jsonl: everything else."""
import json, os, collections
R = os.path.expanduser("~/kamal/phonics-model"); O = f"{R}/round1/data"
rows = []
for x in map(json.loads, open(f"{R}/webharvest/manifest.jsonl")):
    x["path"] = f"{R}/webharvest/{x['path']}"; x["spk"] = "wh_" + x["spk"][4:]; x["dur"] = x["duration_s"]; x["origin"] = "webharvest"; rows.append(x)
for x in map(json.loads, open(f"{R}/refdata/manifest.jsonl")):
    x["path"] = f"{R}/refdata/{x['path']}"; x["spk"] = "rd_" + x["spk"][4:]; x["dur"] = x["duration"]; x["origin"] = "refdata"; rows.append(x)
for x in rows:
    assert os.path.exists(x["path"]), x["path"]
    x["id"] = os.path.relpath(x["path"], R).replace("/", "__").replace(".wav", "")
PREF = ["Read Naturally", "Wikimedia", "jbdowse", "Newcastle", "PolyU", "GitHub"]
def rank(x):
    s = x["source"]; k = next((i for i, p in enumerate(PREF) if p in s), 9)
    return (k, len(x.get("flags", [])), x["id"])
val = []
for sid in sorted({x["sid"] for x in rows}):
    c = [x for x in rows if x["sid"] == sid and x["origin"] == "webharvest"]
    val.append(sorted(c, key=rank)[0])
vids = {x["id"] for x in val}
train = [x for x in rows if x["id"] not in vids]
def w(n, r):
    with open(f"{O}/{n}", "w") as f:
        for x in r: f.write(json.dumps({k: v for k, v in x.items() if k != "gates"}, ensure_ascii=False) + "\n")
w("all_real.jsonl", rows); w("val.jsonl", val); w("train_src.jsonl", train)
print(len(rows), "all;", len(val), "val;", len(train), "train")
print("train min per sound", min(collections.Counter(x["sid"] for x in train).values()))
print("val sources", collections.Counter(x["source"] for x in val))
print("train minutes", sum(x["dur"] for x in train) / 60)
