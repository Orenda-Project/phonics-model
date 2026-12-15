"""Voice-specialised mixes: all rows of metadata_K_fric.csv + the chosen voice's rows (all, isolated and connected, incl. cuts) x6 + that voice's rows with the alone flag x2 extra. Speaker order preserved (rows appended)."""
import os, sys
D = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10/data/mix")
rows = [l.rstrip("\n") for l in open(f"{D}/metadata_K_fric.csv") if l.strip()]
for name, spk in (("V1", "vctk_p228"), ("V2", "iso_v03"), ("V3", "harv_0")):
    mine = [l for l in rows if l.split("|")[1] == spk]; iso = [l for l in mine if " 250 " in l.split("|")[2]]
    open(f"{D}/metadata_{name}.csv", "w").write("\n".join(rows + mine * 5 + iso * 2) + "\n"); print(name, spk, "rows", len(mine), "iso", len(iso))
