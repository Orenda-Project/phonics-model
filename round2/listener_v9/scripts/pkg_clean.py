"""Build the CLEAN listener package (phonics-lab format, as pkg_td5b).   python -I pkg_clean.py NAME   -> listener_v9/pkg_clean_NAME/
REFUSES unless runs/NAME and every parent (teacher, c5clean, s1clean) carry a CLEAN_MANIFEST.json written by the clean loaders with the CURRENT allow-list, and the thresholds come from the clean dev pool (calib_NAME_cd_3mb.json).
Files: listener_v7_tiny_3mb.onnx, thresholds.json (key tiny_3mb), sids.json, tiny_info.json, scorer.py, listener_v4_features.py, example.py, CLEAN_SOURCES.json (allow-list + the manifests of the whole chain). Nothing is uploaded."""
import os, sys, json, shutil, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "listener_v7", "scripts")); sys.path.insert(0, HERE)
import allowlist as AL
name = sys.argv[1]; V9 = os.path.dirname(HERE); V7 = os.path.join(os.path.dirname(V9), "listener_v7"); run = os.path.join(V9, "runs", name); out = os.path.join(V9, "pkg_clean_" + name); os.makedirs(out, exist_ok=True)
chain = []
def walk(d):
    m = AL.require_clean_run(d, sealed=True)
    if m["allowlist_md5"] != AL.ALLOW_MD5: raise AL.CleanViolation(f"{d}: trained under another allow-list ({m['allowlist_md5']} != {AL.ALLOW_MD5})")
    chain.append({"run": os.path.basename(d), "kind": m.get("kind"), "sources": m["sources"], "mix": m.get("mix"), "pretrained": m.get("pretrained"), "weights_sha256": m["weights_sha256"]})
    for p in m.get("parents", []): walk(p)
walk(run); assert {c["kind"] for c in chain} >= {"student", "teacher", "stage1"}, chain
for c in chain: assert set(c["sources"]) <= set(AL.SRC), c
cal = json.load(open(os.path.join(V7, "preds", f"calib_{name}_cd_3mb.json")))["shipped_thresholds"]; assert "clean dev pool" in cal["fitted_on"]
onnx = os.path.join(V9, "export", name, "listener_v7_tiny_3mb.onnx"); assert os.path.getmtime(onnx) >= os.path.getmtime(os.path.join(run, "3mb.pt")), "export is older than the sealed student weights: re-run cand_clean.sh"; shutil.copy(onnx, out); info = json.load(open(os.path.join(V9, "export", name, "tiny_info.json"))); json.dump({"3mb": info["3mb"]}, open(os.path.join(out, "tiny_info.json"), "w"), indent=1)
cal["source_scores"] = f"t2/preds/{name}__cdev.npz"; json.dump({"tiny_3mb": cal}, open(os.path.join(out, "thresholds.json"), "w"), indent=1)
for f in ("sids.json", "listener_v4_features.py", "scorer.py", "example.py"): shutil.copy(os.path.join(V9, "pkg_td5b", f), out)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
json.dump({"model": name, "licence": AL.A["release_licence"], "allowlist": AL.A, "allowlist_md5": AL.ALLOW_MD5, "chain": chain, "md5": {f: md5(os.path.join(out, f)) for f in ("listener_v7_tiny_3mb.onnx", "thresholds.json", "sids.json")}}, open(os.path.join(out, "CLEAN_SOURCES.json"), "w"), indent=1)
# self-test: the packaged scorer runs and gives a verdict
sys.path.insert(0, out); import importlib, numpy as np; sc = importlib.import_module("scorer"); L = sc.TinyListener(os.path.join(out, "listener_v7_tiny_3mb.onnx"), os.path.join(out, "thresholds.json"), "3mb", "0.1")
r = L.judge((np.random.default_rng(0).standard_normal(16000) * 0.05).astype(np.float32), "cons-m"); assert r["verdict"] in ("correct", "not_sure", "wrong"); print("package", out, "| noise clip ->", r["verdict"], round(r["p_correct"], 3), "| chain", [c["run"] for c in chain], "| onnx md5", md5(os.path.join(out, "listener_v7_tiny_3mb.onnx")))
