"""Variant S: every isolated sound gets its OWN symbol id (170+k, k = index in sorted sound ids), initialised from the mean of its phoneme embeddings.
Isolated rows ('1 0 250 0 <ids> 2') become '1 0 SYM 0 2'. In-word (251) and cut (249) rows are untouched.
usage (.venv-piper): build_S10.py BASE_CKPT OUT_CKPT  -> also data/mix/metadata_S.csv"""
import sys, json, os, torch
R = os.path.expanduser("~/kamal/phonics-model"); D = f"{R}/round2/speaker_r10/data/mix"
ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); names = sorted(ids); sym = {n: 170 + k for k, n in enumerate(names)}
inv = {" ".join(map(str, [v[0], v[1], 250, 0] + v[2:])): k for k, v in ids.items()}
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); E = c["state_dict"]["model_g.enc_p.emb.weight"]
for n in names:
    ph = [x for x in ids[n][2:] if x not in (0, 2)]; E[sym[n]] = E[ph].mean(0)
torch.save(c, sys.argv[2])
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_K.csv") if l.strip()]; out = []; n = 0
for l in rows:
    f, s, p = l.split("|")[:3]
    if p in inv: p = f"1 0 {sym[inv[p]]} 0 2"; n += 1
    out.append(f"{f}|{s}|{p}")
open(f"{D}/metadata_S.csv", "w").write("\n".join(out) + "\n"); print("converted", n, "of", len(rows)); json.dump(sym, open(f"{D}/S_symbols.json", "w"))
