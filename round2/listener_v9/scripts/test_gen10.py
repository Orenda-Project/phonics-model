"""Asserts for the listener stage generator (12-19 families se / tf / td + the averaged stage): never empty, never a duplicate, each family has its own prefix and fields. python3 test_gen10.py (on spark; reads real runs/ and calib files, writes nothing)."""
import json, copy, gen10
st = json.load(open(gen10.V9 + "/stages10.json")); n0 = len(st)
# fabricate: tf1 finished (step.txt / verifier.pt / final.pt are checked on disk, so patch teacher_ready)
real_ready = gen10.teacher_ready
for i in range(240):
    lane = "A" if i % 3 else "B"; c = gen10.next_stage(lane, st)
    assert c and c["name"] not in {s["name"] for s in st}, "empty or duplicate name"
    assert c["gen"] == lane and (c.get("lane", "A") == lane) and c["steps"] >= 1
    if c.get("avg"): assert len(c["avg"]) >= 2 and tuple(c["avg"]) not in {tuple(s["avg"]) for s in st if s.get("avg")} and "3mb" in c["sizes"], "dup/bad avg"
    elif c.get("fam") == "tf":
        assert lane == "B" and c["script"] == "train_teacher11.py" and c["no_eval"] and c["peak_gb"] >= 16 and c["init"] == "c5_chk" and c["name"].startswith("tf") and "MUHMIX" in c["env"] and "AVMIX" in c["env"]
    elif c.get("fam") == "se":
        assert lane == "A" and c["script"] == "train_tiny11.py" and c["args"] == ["--hardneg"] and float(c["env"]["MUHMIX"]) >= 0.15 and float(c["env"]["AVMIX"]) >= 0.10 and c["name"].startswith("se") and c["sizes"] == "3mb" and "teacher" not in c
    elif c.get("fam") == "td":
        assert lane == "A" and c["teacher"].endswith("/final.pt") and c["verifier"].endswith("/verifier.pt") and c["name"].startswith("td")
    else:
        assert gen10.key_train(c) not in {gen10.key_train(s) for s in st if not s.get("avg") and s.get("gen") == lane}, "duplicate config"
        assert lane == "B" and c["sizes"] in ("10mb", "20mb", "10mb,20mb")   # only after TF_MAX teachers: the old bigger students
    st.append(c)
    if c.get("fam") == "tf":   # pretend this teacher finished, so the next lane A stages must be td stages for it
        gen10.teacher_ready = lambda S, done={c["name"]} | {s["name"] for s in st if s.get("fam") == "tf"}, r=real_ready: S["name"] in done or r(S)
assert len(st) == n0 + 240
fams = [s.get("fam") for s in st[n0:]]
assert fams.count("tf") == gen10.TF_MAX and fams.count("td") >= gen10.TD_PER_TEACHER and fams.count("se") >= 5, "families present: " + str({f: fams.count(f) for f in set(fams)})
for T in [s["name"] for s in st if s.get("fam") == "tf"]: assert sum(1 for s in st if s.get("fam") == "td" and s["teacher_name"] == T) <= gen10.TD_PER_TEACHER
print("gen10 OK:", {str(f): fams.count(f) for f in set(fams)}, "; first se:", json.dumps([s for s in st[n0:] if s.get("fam") == "se"][0]))
