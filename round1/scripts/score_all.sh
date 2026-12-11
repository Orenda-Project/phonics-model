#!/bin/bash
# Score synthesized sets with the v2 critic against held-out REAL clips, blind, and run gates. usage: score_all.sh OUTNAME RUN [RUN...]
# RUN dirs are synth/<RUN>/stepN/{ls1.0,tgt}; the untuned voice is always added.
R=$HOME/kamal/phonics-model/round1; cd $R/critic_v2; source $R/../.venv-a/bin/activate
export HF_HOME=$R/critic_v2/hf_home PYTHONPATH=$R/critic_v2
OUT=$1; shift; GEN="untuned_ls1.0=$R/synth/untuned/untuned/ls1.0 untuned_tgt=$R/synth/untuned/untuned/tgt"
for run in "$@"; do for d in $R/synth/$run/step*; do s=$(basename $d); GEN="$GEN ${run}_${s}_ls1.0=$d/ls1.0 ${run}_${s}_tgt=$d/tgt"; done; done
python3 compare.py --model model_v2 --real $R/data/val.jsonl --gen $GEN --out $R/scores/$OUT --no-asr > $R/scores/$OUT.txt 2>&1
python3 $R/scripts/gates_run.py $R/data/val_wavs $R/synth/untuned/untuned/ls1.0 $R/synth/untuned/untuned/tgt > $R/scores/gates_$OUT.txt 2>&1
for run in "$@"; do for d in $R/synth/$run/step*; do python3 $R/scripts/gates_run.py $d/ls1.0 $d/tgt >> $R/scores/gates_$OUT.txt 2>&1; done; done
echo done
