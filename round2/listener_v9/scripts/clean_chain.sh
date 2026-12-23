#!/bin/bash
# CLEAN listener chain (12-21). usage: clean_chain.sh STAGE...   stages: s1 c5 tf stu   (each is resumable; a finished stage is skipped)
# Rules: nice 10; a stage starts only when MemAvailable >= START_MIN (56) GB; while it runs, if MemAvailable < 40 GB the stage is stopped by pid and restarted from its checkpoint when memory is back (>= 46).
V9=$HOME/kamal/phonics-model/round2/listener_v9; P=$HOME/kamal/sound-garden-listen/venv/bin/python; cd $V9; export HF_HUB_OFFLINE=1
T=${CLEAN_TEACHER:-tfclean}; S=${CLEAN_STUDENT:-cl1}; STEPS=${CLEAN_STEPS:-7000}
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> logs/clean_chain.log; }
run() {   # run NAME DONEFILE cmd...
  local name=$1 donef=$2; shift 2
  [ -f "$donef" ] && { log "$name already done"; return 0; }
  while true; do
    while [ "$(avail)" -lt ${START_MIN:-56} ]; do log "$name waits: avail $(avail) GB < ${START_MIN:-56}"; sleep 120; done   # 56 not 46: on this box GPU memory is system memory; a teacher start takes ~14 GB in its first minute and must not push the box under 40
    log "$name START avail $(avail) GB"; nice -n 10 "$@" >> logs/clean_$name.log 2>&1 & local pid=$!
    while kill -0 $pid 2>/dev/null; do
      sleep 30
      if [ "$(avail)" -lt 40 ]; then log "$name: avail $(avail) GB < 40, stopping pid $pid (resumes from checkpoint)"; pkill -TERM -P $pid; kill -TERM $pid; sleep 20; pkill -KILL -P $pid 2>/dev/null; kill -KILL $pid 2>/dev/null; break; fi
    done
    wait $pid; local rc=$?
    [ -f "$donef" ] && { log "$name DONE"; return 0; }
    if [ "$(avail)" -ge 40 ] && [ $rc -ne 143 ] && [ $rc -ne 137 ]; then log "$name FAILED rc=$rc (see logs/clean_$name.log)"; return 1; fi
    sleep 60
  done
}
for st in "$@"; do
  case $st in
    s1) run ${CLEAN_S1:-s1clean} runs/${CLEAN_S1:-s1clean}/step.txt $P -I scripts/train_s1_clean.py --name ${CLEAN_S1:-s1clean} --steps 1000 --workers 4 --ckpt-every 100 || exit 1;;
    c5) SKIP_VERIFY=1 run ${CLEAN_C5:-c5clean} runs/${CLEAN_C5:-c5clean}/step.txt $P -I scripts/train_teacher11.py --name ${CLEAN_C5:-c5clean} --init ${CLEAN_S1:-s1clean} --steps 800 --kl 0 --lr-enc 2e-5 --lr-head 5e-4 --list clean --data "" --packs "" || exit 1;;
    tf) run $T runs/$T/step.txt $P -I scripts/train_teacher11.py --name $T --init ${CLEAN_C5:-c5clean} --steps 800 --kl 0.5 --list clean --data "" --packs "" || exit 1;;
    stu) run $S runs/$S/done.flag bash -c "$P -I scripts/train_tiny11.py --teacher runs/$T/final.pt --verifier runs/$T/verifier.pt --bs 96 --workers 4 --ckpt-every 500 --sizes 3mb --narrow 0.35 --list clean --data '' --packs '' --steps $STEPS --name $S --lr ${CLEAN_LR:-2e-3} --seed ${CLEAN_SEED:-451} \$(cat runs/$S/resume.args 2>/dev/null) && touch runs/$S/done.flag" || exit 1;;
  esac
done
log "chain finished: $*"
