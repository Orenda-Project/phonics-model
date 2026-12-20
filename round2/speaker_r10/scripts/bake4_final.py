"""Assemble res/bake4/final_p228 = bake3 final with ONLY the judge-improved sounds swapped in. usage: bake4_final.py WON.json
WON.json: {sid: {"round": "r1", "judge": "better", "reason": "..."}}; take wavs and settings come from res/bake4/<round>/{<sid>.wav, selection.json}.
best_clean.json keeps the bake3 format (v6/t5 fields = teacher score where known) plus per entry: source (model_voice, or bake3's source for untouched sounds), bake4 = true/false, and for swapped sounds the settings (target_dur, noise_scale, noise_w, draw, seed, length_scale) and the judge verdict."""
import sys, os, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
won = json.load(open(sys.argv[1])); B3 = f"{S}/res/bake3/final_p228"; OUT = f"{B4}/final_p228"
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(f"{OUT}/best_clean")
for f in os.listdir(f"{B3}/best_clean"): shutil.copy(f"{B3}/best_clean/{f}", f"{OUT}/best_clean/{f}")
bc = json.load(open(f"{B3}/best_clean.json")); syn = {}
for sid, w in won.items():
    sel = json.load(open(f"{B4}/{w['round']}/selection.json"))[sid]; shutil.copy(f"{B4}/{w['round']}/{sid}.wav", f"{OUT}/best_clean/{sid}.wav")
    if "model" in sel:
        onx = f"{S}/exports/{sel['model']}_fixnoise.onnx"
        for d in (f"{S}/res/bake3/exports", f"{B4}/exports"):
            if not os.path.exists(onx): onx = f"{d}/{sel['model']}_fixnoise.onnx"
        syn[sel["model"]] = syn.get(sel["model"]) or Synth(onx, "vctk_p228"); ls = syn[sel["model"]].ls_for(sid, sel["T"])
        bc[sid] = {"v6": None, "target_dur": sel["T"], "noise_scale": sel["ns"], "noise_w": sel["nw"], "draw": sel["draw"], "seed": sel["seed"], "length_scale": round(ls, 4), "source": sel["model"] + "_vctk_p228", "t5": None}
    else: bc[sid] = {"v6": None, "source": "bake4_cut_variant:" + str(sel.get("src_id")), "wav_from": sel["wav"], "t5": None}
    bc[sid].update({"bake4": True, "bake4_round": w["round"], "note": "bake4 take; v6/t5 not computed (no teacher score); judge: " + w.get("judge", "") + " | " + w.get("reason", "")[:300],
                    "held_out": {k: sel.get(k) for k in ("PA", "PB", "PAB", "vt_x", "vt_t", "wx", "wt")}})
for sid in bc:
    if sid not in won: bc[sid]["bake4"] = False
json.dump(bc, open(f"{OUT}/best_clean.json", "w"), indent=1, ensure_ascii=False); print("final_p228:", len(os.listdir(f"{OUT}/best_clean")), "wavs; swapped:", sorted(won))
