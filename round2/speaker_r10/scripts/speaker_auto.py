"""Pure helpers for the overnight auto-gate / auto-switch of the speaker queue (imported by queue_overnight.py; no side effects, no daemon).
Inputs are the existing logs: logs/vowtest.txt ("<tag>x3: vowel heard A/B | m/n/sh/l/y C/D | ...") and logs/ruler.txt ("<tag without _>: mean_v6 0.570 ...")."""
import re, os
BASE_RULER = 0.573; MARGIN = 0.03          # X2_8000's ruler; reject a candidate more than 0.03 below it
def x3(path="logs/vowtest.txt"):           # tag -> (m/n/sh/l/y heard, vowel heard); later lines win
    d = {}
    for l in open(path, errors="replace"):
        m = re.match(r"(\w+)x3: vowel heard (\d+)/\d+ \| m/n/sh/l/y (\d+)/\d+", l)
        if m: d[m.group(1)] = (int(m.group(3)), int(m.group(2)))
    return d
def rulers(path="logs/ruler.txt"):         # ruler tag (underscores removed) -> mean v6
    d = {}
    for l in open(path, errors="replace"):
        m = re.match(r"(\w+): mean_v6 ([\d.]+)", l)
        if m: d[m.group(1)] = float(m.group(2))
    return d
def ruler_of(tag, rul): return rul.get(tag.replace("_", ""), BASE_RULER if tag == "X2_8000" else None)
def pick_best(x3d, rul):
    """Fewest m/n/sh/l/y, then fewest vowel heard, then highest ruler; only tags whose ruler exists and is >= BASE_RULER - MARGIN."""
    ok = [(v, -ruler_of(t, rul), t) for t, v in x3d.items() if ruler_of(t, rul) is not None and ruler_of(t, rul) >= BASE_RULER - MARGIN]
    return min(ok)[2] if ok else None
def run_of(tag): return tag.rsplit("_", 1)[0]
def step_of(tag): return int(tag.rsplit("_", 1)[1])
def run_results(x3d, run): return sorted((step_of(t), t) for t in x3d if "_" in t and run_of(t) == run and t.rsplit("_", 1)[1].isdigit())
def should_switch(x3d, best, cur, k=4):
    """The current run's last k three-draw results (exports every 500 steps since 12-18, so k=4 = 2000 steps) are all worse than the best."""
    rr = run_results(x3d, cur)
    return len(rr) >= k and all(x3d[t] > x3d[best] for _, t in rr[-k:])
CHAIN = [("Y6", "metadata_Y6.csv", "1e-5"), ("Y7", "metadata_Y3.csv", "1e-5"), ("Y8", "metadata_Y8.csv", "5e-6"), ("Y9", "metadata_Y6.csv", "1e-5"), ("Y3", "metadata_Y3.csv", "1e-5"), ("Y4", "metadata_Y3.csv", "5e-6"), ("Y5", "metadata_Y5.csv", "1e-5")]
def next_variant(used, best, vars_):
    """Y3 -> Y4 -> Y5; when the list is out, restart the best-scoring variant (root run of the best tag) under a new name <root>rN. used = names already started."""
    for n, c, l in CHAIN:
        if n not in used: return n, c, l
    root = re.sub(r"r\d+$", "", run_of(best)); k = 1
    while f"{root}r{k}" in used: k += 1
    c, _, l, _ = vars_[root]; return f"{root}r{k}", c, l

# ---- 12-18 lane B (second concurrent run). Pure helpers; the queue holds the state (st["curB"], st["usedB"]).
B_CHAIN = ["Y10", "Y11"]                   # lane-B variants (preset base/steps in queue_overnight.py); the lane A chain (CHAIN above) never uses these names
MIN_FREE_GB = 40.0                         # Kamal's floor: at least 40 GB of memory stays free at all times
def lane_b_runs(run, b_chain=B_CHAIN): return {r: p for r, p in run.items() if r in b_chain}
def lane_a_runs(run, b_chain=B_CHAIN): return {r: p for r, p in run.items() if r not in b_chain}
def b_next(used_b, b_chain=B_CHAIN):
    for n in b_chain:
        if n not in used_b: return n
    return None
def b_can_start(avail_gb, foreign_gpu_gb, peak_gb, max_foreign_gb): return foreign_gpu_gb <= max_foreign_gb and avail_gb - peak_gb >= MIN_FREE_GB
def b_must_stop(avail_gb_eff): return avail_gb_eff < MIN_FREE_GB

# ---- 12-18 weekend generator (Kamal: training never runs out of work). Pure helpers; the queue holds the history in queue_state.json st["gen"].
# New variants are always around the CURRENT BEST checkpoint: warm start from it, metadata_Y6 mix, lr in GEN_LRS, a new explicit seed, ckpt+export every 250, max GEN_STEPS steps,
# and the queue stops them after 4 worse 3-draw gates (should_switch). A config (base ckpt, csv, lr, seed) is never used twice: the seed advances until the key is new.
GEN_LRS = ["3e-6", "5e-6", "1e-5"]; GEN_CSV = "metadata_Y6.csv"; GEN_STEPS = 1000  # 12-19: every best peaked at step 250-500; 1000 halves exports so the gate keeps up
def cfg_key(c): return (c["base"], c["csv"], c["lr"], int(c["seed"]))
# ---- 12-19 broadened generator (Kamal: genuinely different ideas, not only lr/seed around the best). Rotation (by count of generated runs): Ys -> Yw -> Yf -> Ys ...; each family has its own name prefix, data mix and bases.
#  Ys strict-clean: metadata_Ys.csv (phone recogniser re-filter: no isolated clip with a vowel heard after its consonant target, stops included; weak-sound VCTK cuts re-cut at the vowel onset) from the CURRENT BEST.
#  Yw weak-sound focus: metadata_Yw.csv (Ys + l y ng r w qu zh th-quiet oversampled from their clean clips incl. cleaned vc_aug and VCTK cuts), LOWER lr, from the CURRENT BEST.
#  Yf fresh base: metadata_Ys.csv from the Piper alba base (lr 5e-5) or X2_8000 (lr 2e-5), alternating, to leave the Y_1000 basin.
#  g (old): plain lr/seed variant around the best, metadata_Y6 (kept for gen_variant(..., family="g"); no longer in the rotation: 30 runs, all worse).
ALBA = "../../ckpt/en/en_GB/alba/medium/epoch=999-step=376000.ckpt"      # relative to speaker_r10 (queue prefixes S + "/"); resolves to ~/kamal/phonics-model/ckpt/...
X2_8000 = "runs/X2/ckpts/step8000.ckpt"
FAMILY_ORDER = ["Ys", "Yw"]   # 12-19 16:05: Yf dropped — fresh base at a 1000-step cap plateaus at ~120/35 (Yf39, Yf42, Yf45), it never converges
FAMILY = {"Ys": dict(csv="metadata_Ys.csv", lrs=["3e-6", "5e-6", "1e-5"], bases=["best"]),
          "Yw": dict(csv="metadata_Yw.csv", lrs=["1e-6", "2e-6", "3e-6"], bases=["best"]),
          "Yf": dict(csv="metadata_Ys.csv", lrs=["5e-5", "2e-5"], bases=[ALBA, X2_8000]),
          "Yg": dict(csv=GEN_CSV, lrs=GEN_LRS, bases=["best"])}
def family_of(name): return re.match(r"(Y[a-z])\d+$", name).group(1) if re.match(r"Y[a-z]\d+$", name) else None
def next_family(gen):
    """the family of the next generated run: strict rotation over FAMILY_ORDER by the number of rotation runs already generated (plain Yg history is not counted)."""
    return FAMILY_ORDER[sum(1 for k in gen if family_of(k) in FAMILY_ORDER) % len(FAMILY_ORDER)]
def gen_variant(gen, base, lane="A", family=None):
    """gen = {name: cfg} history (any lane); base = best checkpoint path relative to speaker_r10. Returns a NEW cfg (never empty, never a repeat of a (base, csv, lr, seed) already in gen).
    family None = the next one of the rotation (Ys, Yw, Yf); "g" = old plain variant. cfg carries "family" (prefix) for logs/gen_variants.tsv."""
    fam = {"g": "Yg"}.get(family, family) or next_family(gen); F = FAMILY[fam]; keys = {cfg_key(c) for c in gen.values()}
    n = 1 + max([int(re.sub(r"\D", "", k) or 0) for k in gen] + [0]); k_fam = sum(1 for k in gen if family_of(k) == fam)
    for seed in range(1 + k_fam, 10 ** 6):
        for j in range(len(F["lrs"]) * len(F["bases"])):
            if fam == "Yf": b = F["bases"][(k_fam + j) % len(F["bases"])]; lr = {ALBA: "5e-5", X2_8000: "2e-5"}[b]     # fresh family: alternate the base every run, lr fitted to the base
            else: b = "best"; lr = F["lrs"][(k_fam + j) % len(F["lrs"])]
            c = dict(name=f"{fam}{n}", csv=F["csv"], lr=lr, seed=seed, base=(base if b == "best" else b), steps=GEN_STEPS, lane=lane, family=fam)
            if cfg_key(c) not in keys: return c
