"""gauntlet B (12-20): insert phone-positive stages at the FRONT of lane A / lane B (atomic replace, backup stages10.json.bak1220b once). usage: queue_gb12.py td6a|tf6|td6b ...  (same style as queue_td5more.py)"""
import json, os, copy, sys
p = "stages10.json"; st = json.load(open(p))
if not os.path.exists(p + ".bak1220b"): open(p + ".bak1220b", "w").write(open(p).read())
def S(n): return next(s for s in st if s["name"] == n)
def done(s): return os.path.exists("runs/" + s["name"] + "/step.txt")
def mk(name):
    if name == "tf6":
        s = copy.deepcopy(S("tf5")); s.update(name="tf6", script="train_teacher12.py", seed=506); s["env"] = dict(s["env"], PHPMIX="0.20", PHNMIX="0.04"); s["args"] = [x if x != "--muh 6000 --avc 6000" else "--muh 6000 --avc 6000 --php 6000" for x in s["args"]]; return s
    base = copy.deepcopy(S("td5a")); base.update(script="train_tiny12.py")
    cfg = {"td6a": dict(seed=461, init="se1", teacher_name="tf5", php="0.15"),
           "td6b": dict(seed=462, init="se1", teacher_name="tf6", php="0.15"),
           "td6c": dict(seed=463, init="se1", teacher_name="tf6", php="0.25", lr="2.5e-4"),
           "td6d": dict(seed=464, init="X1", teacher_name="tf6", php="0.15"),
           "td6e": dict(seed=465, init="se1", teacher_name="tf5", php="0.15", child="0.5", wtp="0.4"),
           "td6g": dict(seed=467, init="se1", teacher_name="tf6", php="0.25", child="0.5", wtp="0.55"),
           "td6h": dict(seed=468, init="X1", teacher_name="tf6", php="0.15", child="0.5", wtp="0.4"),
           "td6i": dict(seed=469, init="se1", teacher_name="tf6", php="0.15", child="0.5", wtp="0.7"),
           "td6f": dict(seed=466, init="se1", teacher_name="tf6", php="0.15", child="0.5", wtp="0.4")}[name]
    php = cfg.pop("php"); child = cfg.pop("child", None); wtp = cfg.pop("wtp", None); tn = cfg["teacher_name"]; base.update(name=name, **cfg); base["teacher"] = f"../listener_v9/runs/{tn}/final.pt"; base["verifier"] = f"../listener_v9/runs/{tn}/verifier.pt"
    base["env"] = dict(base["env"], PHPMIX=php, PHNMIX="0.04")
    if child: base["env"]["PHCHILD"] = child
    if wtp: base["env"]["WRONGTP"] = wtp
    return base
names = set(s["name"] for s in st)
for n in sys.argv[1:]:
    if n in names: print("exists", n); continue
    s = mk(n); lane = s.get("lane", "A")
    first = next((i for i, x in enumerate(st) if x.get("lane", "A") == lane and not done(x) and not os.path.exists("runs/" + x["name"] + "/step.txt")), len(st))
    st[first:first] = [s]; print("queued", n, "lane", lane, "at", first)
open(p + ".tmp", "w").write(json.dumps(st, indent=1)); os.replace(p + ".tmp", p)
