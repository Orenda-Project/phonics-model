"""Unit test of the clean allow-list (CPU, no audio decoded for the big checks).  python -I test_clean_allowlist.py   -> prints ALL OK or raises.
Fails if a child row, a ReadingCraft / teacher row, or any source that is not on round2/clean_allowlist.json can get into a clean build."""
import os, sys, json, glob
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "listener_v7", "scripts")); sys.path.insert(0, HERE)
import allowlist as AL
from lib6 import V6, R2
V7 = os.path.join(R2, "listener_v7"); V9 = os.path.join(R2, "listener_v9"); n = 0
def refused(row, why):
    global n; n += 1
    try: AL.check(row, "test")
    except AL.CleanViolation: return
    raise AssertionError("NOT refused (%s): %s" % (why, row))
J = lambda p: [json.loads(l) for l in open(p)]
# 1. synthetic rows
VP = R2 + "/vctk_cuts/wavs_approved/x.wav"
assert AL.check(dict(src="vctk_cut", spk="vctk_p225", grp="adult", path=VP)) == "vctk"
refused(dict(src="vctk_cut", spk="vctk_p225", grp="child", path=VP), "child grp")
refused(dict(src="vctk_cut", spk="vctk_s5", grp="adult", path=VP), "deny speaker")
refused(dict(src="vctk_cut", spk="vctk_p225", grp="adult", path="/x/round2/listener_v6/clips6/a.wav"), "path outside roots")
refused(dict(src="readingcraft", spk="rc", grp="adult", path=VP), "readingcraft")
refused(dict(src="human_teacher", spk="t", grp="adult", path=VP), "teacher")
refused(dict(src="vctk_cut", spk="p1", grp="adult", path=R2 + "/vctk_cuts/wavs_approved/readingcraft_a.wav"), "readingcraft in path")
refused(dict(src="cp", spk="cp_1", grp="adult", age="teens"), "teens")
refused(dict(src="cp", spk="cp_1", grp="child", age="twenties"), "child cp")
refused(dict(src="so762", spk="so_1", grp="adult", age=30), "so762")
refused(dict(src="so762", spk="so_1", grp="child", age=7), "so762 child")
refused(dict(src="nnces", spk="nn_1", grp="child"), "nnces"); refused(dict(src="early_literacy", spk="e", grp="child"), "elit"); refused(dict(src="chaski", spk="c", grp="adult", path="x"), "chaski"); refused(dict(src="hillenbrand", spk="h", grp="adult"), "hillenbrand")
refused(dict(src=None, spk="x"), "no src"); refused(dict(spk="x", path=VP), "missing src")
assert AL.check(dict(src="cp", spk="cp_1", grp="adult", age="thirties")) == "common_phone" and AL.check(dict(src="l2arctic", spk="l2_ABA", grp="adult")) == "l2_arctic"
# 2. every REAL registry / negative row of the old pipeline that is not VCTK must be refused; every child / restricted row must be refused
real = J(V6 + "/registry6.jsonl") + J(V7 + "/work/registry7_extra.jsonl") + J(V9 + "/work/v9_pos.jsonl")
kept = [r for r in real if AL.allowed(r)]
assert kept and all(r["src"] == "vctk_cut" for r in kept), {r["src"] for r in kept}
for r in real:
    if r["src"] in ("readingcraft", "human_teacher", "chaski", "hillenbrand") or r.get("grp") == "child" or r["arm"] in ("r2", "r3", "chk", "chk_flag", "pcoll"): refused(r, "old registry row")
for f in (V6 + "/neg6.jsonl", V7 + "/work/neg7_extra.jsonl", V9 + "/work/v9_neg.jsonl"):
    for r in J(f): refused(r, "old negative row " + f)
# 3. packs: only the two allow-listed packs load; children / teens can never be drawn; child packs raise
for bad in ("listener_v4/work/so762", "listener_v7/work/nnces", "listener_v7/work/elit"):
    n += 1
    try: AL.clean_pack(os.path.join(R2, bad)); raise AssertionError("pack loaded: " + bad)
    except AL.CleanViolation: pass
for idxf in ("listener_v4/work/so762", "listener_v7/work/nnces", "listener_v7/work/elit"):
    rows = J(os.path.join(R2, idxf + ".idx.jsonl")); ch = [r for r in rows if r.get("grp") == "child"]
    assert ch, idxf
    for r in ch[:3000] + rows[-200:]: refused(r, "child pack row " + idxf)
import ds_clean as DC
pk = DC.packs(lambda *a: None)
for p in pk:
    live = [r for r in p.idx if r["split"] != "excluded"]
    assert live and all(r.get("grp") == "adult" and r.get("age") != "teens" for r in live), p.clean_source
assert pk[0].excluded.get("train", 0) > 20000, "Common Phone teens were not excluded"
# 4. the clean builder's own row lists: allow-listed, adult, train speakers only, no dev speaker; dev lists hold only dev speakers
tr = DC.approved("train") + DC.cuts("train"); dv = DC.approved("dev") + DC.cuts("dev")
assert len(tr) > 20000 and len(dv) > 500
assert all(AL.check(r) == "vctk" for r in tr + dv) and not ({AL.vspk(r["spk"]) for r in tr} & AL.DEV) and {AL.vspk(r["spk"]) for r in dv} <= AL.DEV
# 4b. no cut-out chosen by the old v6 teacher is an approved positive (train or dev); they are ordinary pseudo-label candidates
gated = DC.model_gated(); assert 200 < len(gated) < 2000, len(gated)
appr_files = {os.path.basename(r["path"]) for r in DC.approved("train") + DC.approved("dev")}
if AL.A.get("human_approved_cutouts", {}).get("approval"):   # round 4: in only because the allow-list records a human approval of exactly this set (count must match)
    assert AL.A["human_approved_cutouts"]["count"] == len(gated) == 313 and "human-approved (bulk, Kamal 2026-12-22)" == AL.A["human_approved_cutouts"]["approval"] and not DC.excluded_cutouts()
    assert len(appr_files & gated) > 250 and DC.cutouts_313_status().startswith("human-approved")
    os.environ["CLEAN_DROP_313"] = "1"; assert DC.excluded_cutouts() == gated; del os.environ["CLEAN_DROP_313"]
else: assert not (appr_files & gated)
# 4c. fail-closed defaults: the trainers default to --list clean; a manifest is tied to its weights
for f in ("train_teacher11.py", "train_tiny11.py"): assert 'add_argument("--list", default="clean")' in open(os.path.join(HERE, f)).read(), f
import tempfile, shutil
d = tempfile.mkdtemp(); open(d + "/w.pt", "wb").write(b"abc"); AL.write_manifest(d, {"vctk": 1}, {"kind": "x", "parents": []}); AL.seal(d, ["w.pt"]); AL.require_clean_run(d, sealed=True); open(d + "/w.pt", "wb").write(b"abd"); n += 1
try: AL.require_clean_run(d); raise AssertionError("swapped weights passed")
except AL.CleanViolation: pass
shutil.rmtree(d)
# 5. poisoning: a child / ReadingCraft row slipped into a clean list must raise in the guard the builders call
for bad in (dict(tr[0], grp="child"), dict(tr[0], src="readingcraft"), dict(tr[0], spk="vctk_p241"), dict(tr[0], path="/tmp/chaski_001.wav")):
    n += 1
    try: AL.guard_split(tr[:5] + [bad], "train", "test"); raise AssertionError("poisoned row passed: %s" % bad)
    except AL.CleanViolation: pass
# 6. legacy entry points refuse a clean build of their dirty parts
import ds11
for fn in (lambda: ds11.AVc(lst="clean"),):
    n += 1
    try: fn(); raise AssertionError("ds11.AVc built in clean mode")
    except ValueError: pass
# 7. eval sets hold no train speaker of the clean build (VCTK train speakers vs T2 manifest speakers)
t2 = os.path.join(V9, "t2", "T2_MANIFEST.tsv")
if os.path.exists(t2):
    t2spk = {l.split("\t")[6] for l in open(t2)}; assert not ({r["spk"] for r in tr} & t2spk) and not ({"vctk_" + AL.vspk(r["spk"]) for r in tr} & t2spk)
print("ALL OK", n, "refusal checks; clean rows", len(tr), "train /", len(dv), "dev; packs", {p.clean_source: p.excluded for p in pk})
