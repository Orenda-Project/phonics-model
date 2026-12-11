#!/bin/bash
# Retrain the critic with webharvest + refdata, validation clips held out, leave-one-speaker-out selection.
R=$HOME/kamal/phonics-model/round1; cd $R/critic_v2; source $R/../.venv-a/bin/activate
export HF_HOME=$R/critic_v2/hf_home
python3 - <<'P'
import json,os
D=os.path.expanduser("~/kamal/phonics-model/round1/data")
val={json.loads(l)["id"] for l in open(f"{D}/val.jsonl")}
rows=[json.loads(l) for l in open(f"{D}/all_real.jsonl")]
with open(f"{D}/all_real_noval.jsonl","w") as f:
    for r in rows:
        if r["id"] not in val: f.write(json.dumps(r,ensure_ascii=False)+"\n")
P
python3 train_critic.py --manifests $R/data/all_real_noval.jsonl --out model_v2 2>&1 | grep -v Warn
