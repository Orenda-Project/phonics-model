"""Dry tests of the switch rules (pure functions, fabricated x3/ruler data). python3 test_speaker_auto.py"""
import speaker_auto as SA
V = {"Y": ("metadata_Y.csv", 60000, "2e-5", ""), "X2": ("metadata_X2.csv", 30000, "5e-5", "")}
x = {"X2_8000": (30, 112), "Y_1000": (25, 99), "Y_2000": (35, 110), "Y_3000": (31, 106), "Y_4000": (20, 90)}
r = {"Y1000": 0.570, "Y2000": 0.591, "Y3000": 0.586, "Y4000": 0.50}
assert SA.pick_best(x, r) == "Y_1000", "ruler-rejected Y_4000 (0.50 < 0.536) must not win"
r["Y4000"] = 0.58; assert SA.pick_best(x, r) == "Y_4000"
assert SA.pick_best({"A_1000": (25, 99), "B_1000": (25, 95)}, {"A1000": .57, "B1000": .57}) == "B_1000", "tie on m/n/sh/l/y -> fewer vowels"
assert SA.pick_best({"Q_1000": (1, 1)}, {}) is None, "no ruler -> not eligible"
del x["Y_4000"]; r.pop("Y4000")
assert SA.should_switch(x, "Y_1000", "Y", k=2), "Y_2000 and Y_3000 both worse"
x["Y_4000"] = (20, 90); assert not SA.should_switch(x, "Y_4000", "Y") and not SA.should_switch(x, "Y_1000", "Y", k=2), "last result better -> keep"
del x["Y_4000"]
assert not SA.should_switch({"Y_1000": (25, 99), "Y_2000": (35, 110)}, "Y_1000", "Y", k=2), "needs 2 results"
used = ["Y"]; seq = []
for _ in range(7):
    n, c, l = SA.next_variant(used, "Y_1000", V); used.append(n); seq.append((n, c, l))
print(seq)
assert [s[0] for s in seq] == ["Y6", "Y7", "Y8", "Y9", "Y3", "Y4", "Y5"] and seq[5][2] == "5e-6" and seq[0][1] == "metadata_Y6.csv" and seq[6][1] == "metadata_Y5.csv"
used.append("Y3r1"); assert SA.next_variant(used, "Y3_2000", {**V, "Y3": ("metadata_Y3.csv", 60000, "1e-5", "")})[0] == "Y3r2"
print("ALL OK")
