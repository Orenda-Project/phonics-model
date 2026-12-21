"""Gauntlet S: package a picked set as the release candidate. usage (sound-garden-listen venv, -I): cutout_final.py SETNAME
-> res/cutout/final/{best_clean/*.wav, best_clean.json, CREDITS.md}. Adds the listener v6 verify score (same field as the live takes json) when the v6 model is on this machine. Does not deploy anything."""
import os, sys, json, shutil
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10"); C = f"{S}/res/cutout"; src = f"{C}/{sys.argv[1]}"; out = f"{C}/final"
shutil.rmtree(out, ignore_errors=True); shutil.copytree(src + "/best_clean", out + "/best_clean"); best = json.load(open(src + "/best_clean.json"))
try:
    sys.path.insert(0, f"{S}/scripts"); from bake2_lib import Critics; import soundfile as sf
    c = Critics()
    for sid, b in best.items(): y, _ = sf.read(f"{out}/best_clean/{sid}.wav", dtype="float32"); b["v6"] = round(c.v6ver(y, sid)[0], 3)
except Exception as ex: print("v6 not scored:", repr(ex)[:120])
json.dump(best, open(out + "/best_clean.json", "w"), indent=1, ensure_ascii=False)
L = ["# Credits: phonics sounds cut from real speech (release candidate)", "",
     "Every sound in `best_clean/` is cut from the CSTR VCTK Corpus, version 0.92: Junichi Yamagishi, Christophe Veaux, Kirsten MacDonald, \"CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)\", University of Edinburgh, The Centre for Speech Technology Research (CSTR), 2019, https://doi.org/10.7488/ds/2645.",
     "Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.", "",
     "Changes made: each sound was cut out of one recorded sentence, faded in and out, set to the loudness of the earlier take, and (held sounds only) made longer by at most the factor shown: voiced sounds with Praat overlap-add (PSOLA), unvoiced hiss by repeating the real audio forward and backward. No speech model re-made any audio. No other audio source is used.", "",
     "| sound | VCTK speaker | recording | word | made longer |", "|---|---|---|---|---|"]
for sid, b in best.items():
    j = lambda v: " + ".join(v) if isinstance(v, list) else str(v)
    L.append(f"| {sid} | {b.get('speaker', 'p228')} | {j(b['utt'])} | {j(b['word'])} | {b.get('stretch') or 'joined, see note'} |")
open(out + "/CREDITS.md", "w").write("\n".join(L) + "\n"); print("final", len(best), sorted({b.get("speaker", "p228") for b in best.values()}))
