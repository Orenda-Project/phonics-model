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

# ---- 12-18: two concurrent runs (lane A + lane B), gate over both, memory rules
run = {"Y9r1": 111, "Y10": 222, "Y3": 5}
assert SA.lane_a_runs(run) == {"Y9r1": 111, "Y3": 5} and SA.lane_b_runs(run) == {"Y10": 222}, "lane split"
assert SA.b_next([]) == "Y10" and SA.b_next(["Y10"]) == "Y11" and SA.b_next(["Y10", "Y11"]) is None, "lane B chain order"
assert not set(SA.B_CHAIN) & {c[0] for c in SA.CHAIN}, "lane B names never collide with the lane A chain"
assert SA.b_can_start(54, 0.3, 14, 4) and not SA.b_can_start(53.9, 0.3, 14, 4), "needs 40 GB to stay free after the peak"
assert not SA.b_can_start(90, 12.3, 14, 4), "foreign GPU load high -> no second run"
assert SA.b_must_stop(39.9) and not SA.b_must_stop(40.0)
x2 = {"Y_1000": (25, 99), "Y9r1_250": (30, 100), "Y9r1_500": (31, 101), "Y9r1_750": (32, 102), "Y9r1_1000": (33, 103), "Y10_250": (22, 85), "Y10_500": (21, 84)}
r2 = {"Y1000": .570, "Y9r1250": .57, "Y9r1500": .57, "Y9r1750": .57, "Y9r11000": .57, "Y10250": .58, "Y10500": .56}
assert SA.pick_best(x2, r2) == "Y10_500", "best from lane B wins on m/n/sh/l/y"
assert SA.should_switch(x2, "Y10_500", "Y9r1"), "lane A run all worse than the lane B best -> switch (restarts from the lane B ckpt)"
assert not SA.should_switch(x2, "Y10_500", "Y10"), "lane B own results are not all worse"
assert all(SA.run_of(t) == "Y9r1" for _, t in SA.run_results(x2, "Y9r1")) and len(SA.run_results(x2, "Y9r1")) == 4, "run results are per run"
assert SA.pick_best(x2, {**r2, "Y10500": .50}) == "Y10_250", "a lane B export under the ruler floor is rejected"
print("2-LANE OK")
# ---- 12-19 broadened generator: rotation Ys -> Yw -> Yf, never empty, never a duplicate (base, csv, lr, seed), distinct prefixes and data per family
g = {}; B1 = "runs/Y9/ckpts/step250.ckpt"
for i in range(300):
    c = SA.gen_variant(g, B1 if i < 200 else "runs/Yg9/ckpts/step500.ckpt", "A" if i % 2 else "B")
    assert c and c["name"] not in g and SA.cfg_key(c) not in {SA.cfg_key(x) for x in g.values()}, "duplicate or empty at %d" % i
    fam = SA.FAMILY_ORDER[i % len(SA.FAMILY_ORDER)]; assert c["family"] == fam and c["name"].startswith(fam) and c["steps"] <= 1000, (i, c)
    if fam == "Ys": assert c["csv"] == "metadata_Ys.csv" and c["lr"] in ("3e-6", "5e-6", "1e-5") and c["base"].startswith("runs/Y")
    if fam == "Yw": assert c["csv"] == "metadata_Yw.csv" and c["lr"] in ("1e-6", "2e-6", "3e-6") and c["base"].startswith("runs/Y")   # lower lr than Ys, from the best
    if fam == "Yf": assert c["csv"] == "metadata_Ys.csv" and c["base"] in (SA.ALBA, SA.X2_8000) and c["lr"] == ("5e-5" if c["base"] == SA.ALBA else "2e-5")
    g[c["name"]] = c
assert len(g) == 300 and len({SA.cfg_key(x) for x in g.values()}) == 300, "300 distinct configs"
assert [x["family"] for x in list(g.values())[:4]] == (SA.FAMILY_ORDER * 4)[:4], "rotation follows FAMILY_ORDER"   # 12-19: Yf dropped from the rotation (still generatable on request)
assert all(sum(1 for x in g.values() if x["family"] == f) == 300 // len(SA.FAMILY_ORDER) for f in SA.FAMILY_ORDER), "equal share per family"
assert not any(n in {c[0] for c in SA.CHAIN} | set(SA.B_CHAIN) for n in g), "generated names never collide with the fixed chains"
old = SA.gen_variant({}, B1, "A", family="g"); assert old["name"].startswith("Yg") and old["csv"] == "metadata_Y6.csv", "old plain family still available"
assert SA.family_of("Yg34") == "Yg" and SA.family_of("Ys35") == "Ys" and SA.family_of("Y9") is None
print("GENERATOR OK (300 distinct, never empty, equal share per family)")
print("ALL OK")
