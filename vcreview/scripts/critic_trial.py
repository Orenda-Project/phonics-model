"""The key test: does adding converted clips (other voices) to the critic's training data raise accuracy on a REAL held-out speaker?
Run on spark in vcreview/ with ../.venv-a, HF_HOME=~/kamal/phonics-model/critic/hf_home HF_HUB_OFFLINE=1.
  python scripts/critic_trial.py MODE [MODE ...]      (MODE = f0 plain cbvc; trial/manifest_MODE.jsonl must exist)
Two folds (we have only two real speakers): A = train on the course voice, test on the teacher; B = train on the teacher, test on the course voice.
Converted clips in a fold come ONLY from the training speaker's own clips (no leak of the test speaker). Training goes through critic/train_critic.py
(--fixed config, no selection). Controls: real only; real only with 5x more augmentation (same number of rows as real + converted); converted only.
Paired comparison on the same test clips: bootstrap over clips for the difference in top-1."""
import sys, os, json, subprocess, itertools
import numpy as np
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H = os.path.abspath(os.path.join(V, ".."))
C = os.path.join(V, "critic")
sys.path.insert(0, C)
modes = sys.argv[1:]
SEEDS = [int(x) for x in os.environ.get("CT_SEEDS", "0,1,2,3,4").split(",")]  # seed changes the MLP start weights (the augmented clips are cached, so the same draw is reused)
rows = [json.loads(l) for l in open(os.path.join(H, "refdata", "manifest.jsonl"))]
for r in rows:
    r["path"] = os.path.join(H, "refdata", r["path"])
real = {"course": [r for r in rows if r["source"] == "readingcraft" and r["status"] == "real"],
        "teacher": [r for r in rows if r["source"] == "human_ak2" and r["status"] == "real"]}
W = os.path.join(V, "work", "critic_runs_" + "_".join(modes)); os.makedirs(W, exist_ok=True)


def dump(name, rs):
    p = os.path.join(W, name + ".jsonl")
    with open(p, "w") as f:
        for r in rs: f.write(json.dumps(r) + "\n")
    return p


def conv_rows(mode, origin, voices):
    out = []
    for l in open(os.path.join(V, "trial", f"manifest_{mode}.jsonl")):
        r = json.loads(l)
        if (r["src_source"] == "readingcraft") == (origin == "course") and r["spk"][3:] in voices:
            r["path"] = os.path.join(V, r["path"]); out.append(r)
    return out


V5 = ["p225", "p276", "p299", "p232", "p334"]; VHELD = ["p345"]
folds = {"A_train_course_test_teacher": ("course", "teacher"), "B_train_teacher_test_course": ("teacher", "course")}
CFGS = {"wavlm10_gates_mlp": "wavlm:10:1:mlp", "wavlm8_gates_lr": "wavlm:8:1:lr"}
from critic_lib import load_model, read_manifest
from features import Embedder
from score import score_items
res = []
embs = {}
for fold, (tr, te) in folds.items():
    test = real[te]
    for cname, cfg in CFGS.items():
        conds = {"real_only": (real[tr], 6, None), "real_only_aug30": (real[tr], 30, None)}
        for mode in modes:
            conds[f"real+conv5_{mode}"] = (real[tr] + conv_rows(mode, tr, V5), 6, mode)
            conds[f"real+conv1_{mode}"] = (real[tr] + conv_rows(mode, tr, V5[:1]), 6, mode)
            conds[f"conv5_only_{mode}"] = (conv_rows(mode, tr, V5), 6, mode)
        for (cond, (trainrows, aug, mode)), seed in itertools.product(conds.items(), SEEDS if cfg.endswith("mlp") else SEEDS[:1]):  # LR has no random init
            tag = f"{fold}__{cname}__{cond}__s{seed}"
            mp = dump(tag + "_train", trainrows)
            md = os.path.join(W, tag + "_model")
            cmd = [sys.executable, os.path.join(C, "train_critic.py"), "--manifests", mp, "--out", md, "--fixed", cfg, "--augment", str(aug), "--aug-max-per-sid", "99", "--no-loso"]
            log = subprocess.run(cmd, capture_output=True, text=True, cwd=C, env={**os.environ, "CRITIC_SEED": str(seed)})
            if log.returncode:
                print("FAIL", tag, log.stderr[-400:]); continue
            model = load_model(md)
            enc = model[0]["encoder"]
            if enc not in embs: embs[enc] = Embedder(enc)
            sc = score_items(model, test, asr=False, embedder=embs[enc])
            known = [s for s in sc if s["intended_in_model"]]
            top1 = [int(s["top1"] == s["sid"]) for s in known]
            top3 = [int(s["sid"] in s["top3"]) for s in known]
            pint = [s["p_intended"] for s in known]
            # converted held-out voice (informational): same sound ids, p6
            res.append({"fold": fold, "cfg": cname, "cond": cond, "seed": seed, "n_train_clips": len(trainrows), "n_train_rows": model[0]["n_train_rows"], "n_test": len(known), "n_test_all": len(sc),
                        "top1": float(np.mean(top1)), "top3": float(np.mean(top3)), "p_intended": float(np.mean(pint)), "hit1": top1, "hit3": top3, "paths": [s["path"] for s in known]})
            print(f"{tag:90s} n={len(known)} top1={np.mean(top1):.3f} top3={np.mean(top3):.3f} p={np.mean(pint):.3f}", flush=True)
json.dump(res, open(os.path.join(V, "results", "critic_trial_" + "_".join(modes) + ".json"), "w"))
    # written at the end only; the loop prints each run
