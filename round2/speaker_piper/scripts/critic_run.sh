#!/bin/bash
# critic v2 (round 1) on synthesized sets, blind against held-out real clips. usage: critic_run.sh OUTNAME NAME [NAME...]   (reads out/NAME/seed{0,1,2})
R=$HOME/kamal/phonics-model; SP=$R/round2/speaker_piper; cd $R/round1/critic_v2; source $R/.venv-a/bin/activate
export HF_HOME=$R/round1/critic_v2/hf_home PYTHONPATH=$R/round1/critic_v2
OUT=$1; shift; GEN=""
for n in "$@"; do for s in 0 1 2; do [ -d $SP/out/$n/seed$s ] && GEN="$GEN ${n}_s$s=$SP/out/$n/seed$s"; done; done
mkdir -p $SP/scores; python3 compare.py --model model_v2 --real $R/round1/data/val.jsonl --gen $GEN --out $SP/scores/$OUT --no-asr 2>&1 | grep -E "^(model|set|real|[A-Za-z0-9_\.]+ +[0-9]+ +[0-9\.]+)" > $SP/scores/$OUT.txt; cat $SP/scores/$OUT.txt
