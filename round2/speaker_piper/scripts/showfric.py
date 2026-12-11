import json, sys, os
SP = os.path.expanduser("~/kamal/phonics-model/round2/speaker_piper")
t = json.load(open(f"{SP}/out/{sys.argv[1]}/table.json")); b = json.load(open(f"{SP}/out/r1base/table.json")); ref = json.load(open(f"{SP}/scripts/ref_diag1.json"))["summ"]
for s in sys.argv[2:] or list(t):
    m = t[s]["m"]; T = ref["train_converted"][s]; V = ref["real_val"][s]
    print(f"{s:17s} tot {t[s]['total']:.2f}/{b[s]['total']:.2f} vf {m['voiced_frac']:.2f}/{T['voiced_frac']:.2f}/{V['voiced_frac']:.2f} hnr {m['hnr_db']:.1f}/{T['hnr_db']:.1f} cog {m['cog_hz']:.0f}/{T['cog_hz']:.0f}/{V['cog_hz']:.0f} hi4k {m['hi4k']:.2f}/{T['hi4k']:.2f} dur {m['dur']:.2f}/{T['dur']:.2f} L={ {k: round(v, 2) for k, v in t[s]['loss'].items()} }")
