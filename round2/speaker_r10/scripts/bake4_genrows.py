"""usage: bake4_genrows.py MODEL OUT.jsonl DRAWS0-DRAWS1 [sid,sid..] [dense]  -> rows for bake4_feat.py (p228 voice). seeds = crc32 recipe of bake2/3 (distinct per model name)."""
import sys, os, zlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
model, out, dr = sys.argv[1:4]; k0, k1 = map(int, dr.split("-")); sids = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] != "-" else WEAK; dense = "dense" in sys.argv
rows = []
for sid in sids:
    Ts = [0.08, 0.12, 0.18, 0.25] if sid in STOPSET else [0.35, 0.5, 0.7, 0.9, 1.2]
    nss = (0.1, 0.3, 0.5, 0.7, 0.9) if dense else (0.2, 0.5, 0.8); nws = (0.0, 0.15, 0.3, 0.6) if dense else (0.0, 0.3)
    for T in Ts:
        for ns in nss:
            for nw in nws:
                for k in range(k0, k1):
                    seed = zlib.crc32(f"{model}|vctk_p228|{sid}|T{T}|ns{ns}|nw{nw}|d{k}".encode())
                    rows.append({"id": f"{model}|{sid}|{T}|{ns}|{nw}|{k}", "sid": sid, "model": model, "voice": "vctk_p228", "T": T, "ns": ns, "nw": nw, "draw": k, "seed": seed})
open(out, "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(out, len(rows))
