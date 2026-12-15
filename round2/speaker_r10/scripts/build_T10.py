"""Variant T = S2 data with the isolated rows (dedicated symbols 170..216) repeated once more; trained with PRIOR_ONLY=1 (decoder + posterior encoder frozen)."""
import os
D = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10/data/mix")
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_S2.csv") if l.strip()]
iso = [l for l in rows if l.split("|")[2].startswith("1 0 ") and 170 <= int(l.split("|")[2].split()[2]) <= 216]
open(f"{D}/metadata_T.csv", "w").write("\n".join(rows + iso) + "\n"); print(len(rows), "iso", len(iso))
