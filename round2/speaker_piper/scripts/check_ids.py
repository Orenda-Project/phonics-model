"""Check the id sequences used for the 47 sounds against the base voice's phoneme_id_map and against what espeak (en-gb) gives for the example word."""
import json, csv, os, sys
R = os.path.expanduser("~/kamal/phonics-model")
cfg = json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json")); pm = cfg["phoneme_id_map"]; inv_id = {v[0]: k for k, v in pm.items()}
ids = json.load(open(f"{R}/round1/scripts/ids.json"))
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
try:
    from piper_tts.phonemize_espeak import EspeakPhonemizer
    ph = EspeakPhonemizer()
    def esp(w): return "".join("".join(s) for s in ph.phonemize("en-gb-x-rp", w))
except Exception as e:
    import subprocess
    def esp(w): return subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-gb", w], capture_output=True, text=True).stdout.strip()
for sid, i in ids.items():
    body = [inv_id.get(x, "?") for x in i[2:-2:2]]
    print(f"{sid:18s} ipa_uk={inv[sid]['ipa_uk']:4s} ids->{''.join(body):6s} in_map={all(c in pm for c in inv[sid]['ipa_uk'])} example={inv[sid]['example']:7s} espeak={esp(inv[sid]['example'])}")
