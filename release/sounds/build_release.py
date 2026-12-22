"""Build the 2026-12-22 release set of 47 sounds: VCTK cut-outs (45) + the two live model takes kept (cons-r, r-or).
usage: build_release.py <cutout_final_dir> <live_best_clean_dir> <out_dir>   -> out_dir/takes/*.wav, out_dir/takes.json"""
import json, shutil, sys, os, hashlib
cut, live, out = sys.argv[1:4]
KEEP_LIVE = ["cons-r", "r-or"]
meta = json.load(open(f"{cut}/best_clean.json")); os.makedirs(f"{out}/takes", exist_ok=True); rel = {}
for sid, m in sorted(meta.items()):
    dst = f"{out}/takes/{sid}.wav"
    if sid in KEEP_LIVE:
        shutil.copy(f"{live}/{sid}.wav", dst)
        rel[sid] = {"kind": "model", "source": "Model take (Piper VITS Yg9_250, speaker p228 voice); not a human recording",
                    "reason": "The blind judge rated the human cut-out worse than the live model take for this sound, so the live take is kept.", "speaker": None}
    else:
        shutil.copy(f"{cut}/best_clean/{sid}.wav", dst)
        rel[sid] = {"kind": "human", "source": m["source"], "licence": "CC BY 4.0", "speaker": m["speaker"], "utt": m["utt"], "word": m["word"],
                    "stretch": m["stretch"], "cut_start_s": m["src_start"], "cut_end_s": m["src_end"]}
    rel[sid]["md5"] = hashlib.md5(open(dst, "rb").read()).hexdigest()
json.dump(rel, open(f"{out}/takes.json", "w"), indent=1, sort_keys=True)
print(len(rel), "sounds;", sum(v["kind"] == "human" for v in rel.values()), "human;", [k for k, v in rel.items() if v["kind"] == "model"])
