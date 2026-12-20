"""cons-w has no human-trained class: raw peak posterior of the w token (xlsr = selection side, timit = judge side) + tails. usage: bake4_wana.py PREFIX [PREFIX..]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
import bake4_rank as K, json
import huggingface_hub as h
vx = json.load(open(h.hf_hub_download(MODELS["xlsr"], "vocab.json"))); vt = json.load(open(h.hf_hub_download(MODELS["timit"], "vocab.json")))
ix, it = vx["w"], vt["w"]; NX, NT = 392, 44; rows = []
for p in sys.argv[1:]:
    X, M = K.load_parts(p)
    for x, m in zip(X, M):
        if m["sid"] != "cons-w": continue
        m["wx"] = float(x[ix]); m["wt"] = float(x[2 * NX + it]); rows.append(m)
rows.sort(key=lambda m: -m["wx"])
clean = [m for m in rows if m["wx"] >= .9 and m["wt"] >= .9 and m["vt_x"] <= .1 and m["vt_t"] <= .1]
print("both-recognisers w, no vowel at the end:", len(clean), "of", len(rows))
for m in clean[:12]: print("  ", m["id"][:44].ljust(44), "dur %.2f" % m["dur"])
import json as _j; _j.dump([m["id"] for m in clean], open(os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10/res/bake4/feat/w_clean_ids.json"), "w"))
for m in rows[:25] + [m for m in rows if m["id"].split("|")[0] in ("LIVE", "BAKE3")]:
    print(m["id"][:44].ljust(44), "wx %.2f wt %.2f vt_x %.2f vt_t %.2f dur %.2f" % (m["wx"], m["wt"], m["vt_x"], m["vt_t"], m["dur"]))
print("n", len(rows), "wx>.5:", sum(m["wx"] > .5 for m in rows), "wt>.5:", sum(m["wt"] > .5 for m in rows), "both:", sum(m["wx"] > .5 and m["wt"] > .5 for m in rows))
