#!/bin/bash
# per-voice ruler (4 draws x 47 sounds) for every new V1/V2/V3 export; appends to logs/vdog.txt. Before-values (R5000, 3 draws): p228 0.584, iso_v03 0.565, harv_0 0.605
cd ~/kamal/phonics-model/round2/speaker_r10
declare -A VO=([V1]=vctk_p228 [V2]=iso_v03 [V3]=harv_0)
while [ $(date +%s) -lt 1797400800 ]; do
  for o in $(ls exports/V[123]_*.onnx 2>/dev/null | sort -V); do
    b=$(basename $o .onnx); [ -f exports/$b.done ] || continue; tag=$(echo $b | tr -d _); [ -f res/ruler/$tag/s6.jsonl ] && continue
    run=${b%%_*}; export SPKS=${VO[$run]} REPS=4
    source ~/kamal/phonics-model/.venv-piper/bin/activate; nice -n 15 python scripts/ruler10.py synth $o $tag >/dev/null 2>&1; deactivate
    D=res/ruler/$tag; (cd ~/kamal/phonics-model/round2/speaker_r9/scripts && HF_HUB_OFFLINE=1 nice -n 15 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py ~/kamal/phonics-model/round2/speaker_r10/$D/clips.jsonl ~/kamal/phonics-model/round2/speaker_r10/$D/s6.jsonl >/dev/null 2>&1)
    echo "$b $(python3 scripts/ruler10.py voices $tag)" >> logs/vdog.txt
  done
  sleep 120
done
