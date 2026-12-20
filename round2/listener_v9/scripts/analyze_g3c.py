"""Analysis of the frozen gate-3 set.  python3 analyze_g3.py DIR  (DIR has G3_LABELS.tsv, G3_SCORES.tsv)
Accept % on CLEAN clips (draw 0 = the frozen set), speaker-cluster bootstrap (B=4000, same resample for every model, paired difference vs X1)."""
import sys, csv, collections, numpy as np, json
D = sys.argv[1]; VAR = sys.argv[2] if len(sys.argv) > 2 else "ship"; B = 4000
lab = {r["gid"]: r for f in ("G3_LABELS.tsv", "G3NNP_LABELS.tsv") for r in csv.DictReader(open(D + "/" + f), delimiter="\t")}
sc = collections.defaultdict(dict)   # model -> (gid, draw) -> accept
for r in csv.DictReader(open(D + "/G3_SCORES_v3.tsv"), delimiter="\t"):
    sc[r["model"]][(r["gid"], int(r["draw"]))] = int(r["acc_ship" if VAR == "ship" else "acc_pf"])
models = [m for m in ["X1", "td5a", "td5b", "td5d", "td5e", "td5f", "td5c"] if m in sc]; gids = sorted(lab)
isclean = lambda g: lab[g]["src_label"] in ("CLEAN", "VHEARD")
iscons = lambda g: lab[g]["src_label"] in ("CLEAN", "VOWEL") or lab[g]["sound"].startswith(("stop", "cons", "digraph", "extra"))
def sel(name):
    DEC = lambda g: lab[g]["part"] in ("T2H", "NNP")
    return {"DEC=T2H+NN clean": lambda g: isclean(g) and DEC(g), "DEC cons": lambda g: isclean(g) and DEC(g) and iscons(g), "DEC vowel": lambda g: isclean(g) and DEC(g) and not iscons(g),
            "NN clean": lambda g: isclean(g) and lab[g]["part"] == "NNP", "NN cons clean": lambda g: isclean(g) and lab[g]["part"] == "NNP" and iscons(g), "NN vowel clean": lambda g: isclean(g) and lab[g]["part"] == "NNP" and not iscons(g),
            "NN ALL correct": lambda g: lab[g]["part"] == "NNP", "NN ALL cons": lambda g: lab[g]["part"] == "NNP" and iscons(g), "DEC ALL correct (no label filter)": lambda g: DEC(g),
            "NN cons VOWEL_HEARD": lambda g: lab[g]["part"] == "NNP" and lab[g]["src_label"] == "VOWEL",
            "NN nasal/liquid/glide clean": lambda g: isclean(g) and lab[g]["part"] == "NNP" and lab[g]["sound"] in ("cons-m", "cons-n", "cons-l", "cons-r", "cons-w", "cons-y", "digraph-ng"),
            "NN stops clean": lambda g: isclean(g) and lab[g]["part"] == "NNP" and lab[g]["sound"].startswith("stop"), "NN fricatives clean": lambda g: isclean(g) and lab[g]["part"] == "NNP" and lab[g]["sound"] in ("cons-f", "cons-s", "cons-v", "cons-z", "cons-h", "digraph-sh", "digraph-th-quiet", "digraph-th-voiced", "digraph-zh"),
            "ALL": lambda g: isclean(g), "T2H": lambda g: isclean(g) and lab[g]["part"] == "T2H", "VAL": lambda g: isclean(g) and lab[g]["part"] == "VAL",
            "T2H_cons": lambda g: isclean(g) and lab[g]["part"] == "T2H" and iscons(g), "T2H_vowel": lambda g: isclean(g) and lab[g]["part"] == "T2H" and not iscons(g),
            "ALL_cons": lambda g: isclean(g) and iscons(g), "ALL_vowel": lambda g: isclean(g) and not iscons(g), "t1c": lambda g: isclean(g) and lab[g]["stratum"] == "t1c",
            "BOTH_CLEAN(src+ph)": lambda g: isclean(g) and lab[g]["ph_label"] in ("CLEAN", "VHEARD"),
            "VOWEL_HEARD(cons)": lambda g: lab[g]["src_label"] == "VOWEL", "VOWEL_HEARD T2H": lambda g: lab[g]["src_label"] == "VOWEL" and lab[g]["part"] == "T2H",
            "VOWEL_HEARD VAL": lambda g: lab[g]["src_label"] == "VOWEL" and lab[g]["part"] == "VAL"}[name]
rng = np.random.default_rng(7)
def boot(G, draws=(0, 1, 2)):
    spk = np.array([lab[g]["spk"] for g in G]); us = sorted(set(spk)); idx = {u: np.where(spk == u)[0] for u in us}
    A = {m: np.array([np.mean([sc[m][(g, d)] for d in draws]) for g in G]) for m in models}; res = {m: [] for m in models}; dif = {m: [] for m in models}
    for _ in range(B):
        pick = rng.choice(len(us), len(us)); ii = np.concatenate([idx[us[k]] for k in pick])
        for m in models: res[m].append(A[m][ii].mean() * 100)
        for m in models: dif[m].append((A[m][ii].mean() - A["X1"][ii].mean()) * 100)
    out = {}
    for m in models:
        out[m] = dict(acc=A[m].mean() * 100, lo=np.percentile(res[m], 2.5), hi=np.percentile(res[m], 97.5), d=(A[m] - A["X1"]).mean() * 100, dlo=np.percentile(dif[m], 2.5), dhi=np.percentile(dif[m], 97.5), n=len(G), nspk=len(us))
    return out
print("variant", VAR, "| clips", len(gids)); print("src labels:", dict(collections.Counter((lab[g]["part"], lab[g]["src_label"]) for g in gids)))
gids = sorted(lab); cl = [g for g in gids if isclean(g)]; print("CLEAN n", len(cl), "speakers", len({lab[g]["spk"] for g in cl}), "sounds", len({lab[g]["sound"] for g in cl}), "| by part", dict(collections.Counter(lab[g]["part"] for g in cl)))
R = {}
for name in ["DEC=T2H+NN clean", "DEC cons", "DEC vowel", "NN clean", "NN cons clean", "NN vowel clean", "NN ALL correct", "NN ALL cons", "DEC ALL correct (no label filter)", "NN cons VOWEL_HEARD", "NN nasal/liquid/glide clean", "NN stops clean", "NN fricatives clean", "ALL", "T2H", "VAL", "T2H_cons", "T2H_vowel", "ALL_cons", "ALL_vowel", "t1c", "BOTH_CLEAN(src+ph)", "VOWEL_HEARD(cons)"]:
    G = [g for g in gids if sel(name)(g)]
    if len(G) < 3: continue
    r = boot(G); R[name] = r; print(f"\n[{name}] n={len(G)} speakers={r['X1']['nspk']}")
    for m in models: x = r[m]; print(f"  {m:5s} accept {x['acc']:5.1f} [{x['lo']:5.1f},{x['hi']:5.1f}]   diff vs X1 {x['d']:+5.1f} [{x['dlo']:+5.1f},{x['dhi']:+5.1f}]")
G = [g for g in gids if sel("T2H")(g)]; r = boot(G, draws=(0, 1, 2)); R["ALL_3draw"] = r; print("\n[T2H, mean over 3 phone-chain draws]"); [print(f"  {m:5s} {r[m]['acc']:5.1f} [{r[m]['lo']:5.1f},{r[m]['hi']:5.1f}] diff {r[m]['d']:+5.1f} [{r[m]['dlo']:+5.1f},{r[m]['dhi']:+5.1f}]") for m in models]
# per-sound macro (sounds with >=1 clean clip)
snd = collections.defaultdict(list)
for g in cl: snd[lab[g]["sound"]].append(g)
print("\nper-sound macro accept over %d sounds:" % len(snd), {m: round(100 * np.mean([np.mean([sc[m][(g, 0)] for g in v]) for v in snd.values()]), 1) for m in models})
json.dump(R, open(f"{D}/G3_RESULT_v3_{VAR}.json", "w"), indent=1, default=float)
