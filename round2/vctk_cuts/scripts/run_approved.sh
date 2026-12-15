#!/bin/bash
# Detached finisher. Waits for v6 gate scoring, builds the approved set, selfchecks, then atomically publishes metadata_cuts_approved.csv LAST.
cd ~/kamal/phonics-model/round2/vctk_cuts || exit 1
LOG=work/run_approved.log; exec >> $LOG 2>&1; echo "start $(date)"
rm -f metadata_cuts_approved.csv.tmp
while pgrep -f "score_cand[s].py work/cut3" > /dev/null; do sleep 20; done
rm -f work/cut3/s6_all.jsonl
python3 scripts/sanitize.py work/cut3/s6_0.jsonl work/cut3/s6_1.jsonl
N=$(cat work/cut3/s6_[01].jsonl | wc -l); echo "scored lines $N"
if [ "$N" -lt 1638 ]; then
  echo "scoring incomplete, resuming missing"; for i in 0 1; do nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I scripts/score_cands.py work/cut3/gate_$i.jsonl work/cut3/cand_wavs work/cut3/s6_$i.jsonl 3 & done
  wait
  python3 scripts/sanitize.py work/cut3/s6_0.jsonl work/cut3/s6_1.jsonl
fi
cat work/cut3/s6_[01].jsonl > work/cut3/s6_all.jsonl
nice -n 10 ../../.venv-h/bin/python -I scripts/approve.py final work/cut3 work/cut3/s6_all.jsonl . > work/approve_final.out 2>&1 || { echo "approve failed"; echo "FAILED approve.py, see work/approve_final.out" > APPROVED_STATUS.md; exit 1; }
mv metadata_cuts_approved.csv.tmp work/csv_check.csv
nice -n 10 ../../.venv-h/bin/python -I scripts/selfcheck.py . manifest_approved.jsonl work/csv_check.csv wavs_approved > work/selfcheck_approved.out 2>&1 || { echo "selfcheck failed"; { echo "FAILED selfcheck:"; cat work/selfcheck_approved.out; } > APPROVED_STATUS.md; exit 1; }
{ echo "# APPROVED set status ($(date))"; echo; echo "selfcheck: $(cat work/selfcheck_approved.out)"; echo; cat REPORT_approved.md; } > APPROVED_STATUS.md
cp work/csv_check.csv metadata_cuts_approved.csv.new && mv metadata_cuts_approved.csv.new metadata_cuts_approved.csv
echo "published $(date)"
