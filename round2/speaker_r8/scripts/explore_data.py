"""Count real vs converted training clips per sound in the tiny-speaker data (items8.pkl) and show which clips are on the owner's listening page as references."""
import pickle, collections, os, json, sys
R = os.path.expanduser("~/kamal/phonics-model"); ST = f"{R}/round2/speaker_tiny"
d = pickle.load(open(f"{ST}/data/items8.pkl", "rb")); it = d["items"]
real = collections.defaultdict(lambda: collections.Counter()); conv = collections.Counter(); alice = collections.Counter()
for i in it:
    if i["split"] == "train":
        if i["kind"] == "real": real[i["sid"]][i["voice"]] += 1
        else:
            conv[i["sid"]] += 1
            if i["voice"] == "alice": alice[i["sid"]] += 1
print("sid | real_train | conv_train | alice_conv_train | real voices")
for s in d["sids"]: print(s, sum(real[s].values()), conv[s], alice[s], dict(real[s]))
man = [json.loads(l) for l in open(f"{R}/round2/data/manifest.jsonl")]
seen = {}
for r in man:
    if r["kind"] == "real" and r["voice"] in ("rd_t001", "rd_r001"):
        k = "human" if r["voice"] == "rd_t001" else "rc"; seen.setdefault((r["sid"], k), r["id"])
idx = {i["id"]: i for i in it}
print("refs on page: split of each"); c = collections.Counter()
for (s, k), i in seen.items(): c[(k, idx[i]["split"] if i in idx else "absent")] += 1
print(c)
