"""Tiny asserts for the listener stage generator: never empty, never a duplicate. python3 test_gen10.py (on spark; reads real runs/ and calib files, writes nothing)."""
import json, gen10
st = json.load(open(gen10.V9 + "/stages10.json")); n0 = len(st)
for i in range(240):
    lane = "A" if i % 3 else "B"; c = gen10.next_stage(lane, st)
    assert c and c["name"] not in {s["name"] for s in st}, "empty or duplicate name"
    assert c["gen"] == lane and (c.get("lane", "A") == lane) and c["steps"] >= 1
    if c.get("avg"): assert len(c["avg"]) >= 2 and tuple(c["avg"]) not in {tuple(s["avg"]) for s in st if s.get("avg")} and "3mb" in c["sizes"], "dup/bad avg"
    else:
        assert gen10.key_train(c) not in {gen10.key_train(s) for s in st if not s.get("avg") and s.get("gen") == lane}, "duplicate config"
        if lane == "A": assert c["lr"] in gen10.LRS_A and c["sizes"] == "3mb" and c["init"]
        else: assert c["lr"] in gen10.LRS_B + ["1e-3"] and c["sizes"] in ("10mb", "20mb", "10mb,20mb")
    st.append(c)
assert len(st) == n0 + 240
print("gen10 OK: 240 appended, no duplicates;", sum(1 for s in st if s.get("avg")), "averaged stages;", sorted({s["lr"] for s in st if s.get("gen") == "A" and not s.get("avg")}), "lr set A")
