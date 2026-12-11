import sys, os, json, glob, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import decide_lib as D
V = os.path.expanduser("~/kamal/phonics-model/round2/voices")
pil = {l.strip() for l in open(V + "/work/pilot_src.txt") if l.strip()}
rows = []
for f in glob.glob(V + "/work/qf/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["voice"] in ("v01", "v08", "v14") and r["name"] in pil: rows.append(r)
if "--hnr" in sys.argv:
    for m in sorted({r["method"] for r in rows}):
        h = [(r["hnr_conv"] - (r["hnr_src"] or 0)) for r in rows if r["method"] == m and r["hnr_conv"] is not None and r["hnr_src"] is not None and D.klass(r["sid"]) in ("vowel", "sonorant")]
        print(m, "HNR conv-src quantiles", np.round(np.percentile(h, [5, 25, 50, 75, 95]), 1), "conv HNR q", np.round(np.percentile([r["hnr_conv"] for r in rows if r["method"] == m and r["hnr_conv"] is not None and D.klass(r["sid"]) in ("vowel", "sonorant")], [5, 25, 50, 75]), 1))
    sys.exit()
out = []
for k in ["stop", "unvoiced_fricative", "voiced_fricative", "sonorant", "vowel"]:
    print("\n##", k)
    print("method        n   pass  content_med  hnr_drop_med  top reasons")
    for m in ["seedvc", "seedvc_f0", "knnvc", "openvoice", "cosyvoice_vc"]:
        R = [r for r in rows if r["method"] == m and D.klass(r["sid"]) == k]
        if not R: continue
        why = [D.reasons(r) for r in R]; ps = np.mean([not w for w in why]); c = collections.Counter(x for w in why for x in w)
        hd = [r["hnr_conv"] - r["hnr_src"] for r in R if r["hnr_conv"] is not None and r["hnr_src"] is not None]
        print(f"{m:13s} {len(R):3d}  {ps:.2f}   {np.median([r['content_ratio'] for r in R]):.2f}        {np.median(hd) if hd else float('nan'):5.1f}       {dict(c.most_common(4))}")
