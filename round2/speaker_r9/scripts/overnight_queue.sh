#!/bin/bash
# On-spark overnight queue for speaker round 9 (no laptop / ssh / agent needed). Start:  setsid nohup ./overnight_queue.sh > ../logs/overnight_queue.out 2>&1 < /dev/null &
# Dry test of every stage command (25 steps each, nothing saved): ./overnight_queue.sh --dry
# ONE of our trainings at a time, nice 10, no data workers (single process), checkpoint every 500 steps, every stage resumable (re-running the same command resumes ck/NAME.pt).
# Waits for the running vpub vocoder run, then: j9pub -> vint -> j9int -> extension of j9pub until the deadline. A crashed stage is logged, retried once, then the queue moves on. Never touches other users' processes.
R=~/kamal/phonics-model; H=$R/round2/speaker_r9; PY=$R/.venv-a/bin/python; LOG=$H/logs/overnight_status.log; DEADLINE=$(date -d "2026-12-15 11:00 +0500" +%s)
FOC=stop-g,digraph-zh,digraph-ng,cons-v,cons-l,digraph-th-quiet; DRY=0; [ "$1" = "--dry" ] && DRY=1
st(){ echo "$(date '+%F %T') $*" >> $LOG; }
waitmem(){ while [ "$(free -g | awk '/Mem:/{print $7}')" -lt 50 ]; do st "WAIT available memory < 50 GB, not starting"; sleep 120; done; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
if [ $DRY = 1 ]; then VPUB=$H/ck/vbench.pt; VINT=$H/ck/vbench.pt; XAC=$R/round2/speaker_r8/ck/p_joint.pt; XG=$H/ck/vbench.pt; else VPUB=$H/ck/vpub.pt; VINT=$H/ck/vint.pt; XAC=""; XG=""; fi
# run NAME SCRIPT ARGS...   (extra dry args appended last so argparse takes them)
run(){
  local n=$1 s=$2; shift 2; local extra=""; [ $DRY = 1 ] && extra="--bench 25 --name dry_$n"; case $s in train_ac9.py) extra="$extra --g_start 0";; esac
  [ $DRY = 0 ] && [ "$(left)" -lt 900 ] && { st "SKIP $n (deadline)"; return 2; }
  waitmem; local t0=$(date +%s) tl; [ $DRY = 1 ] && tl=900 || tl=$(left)
  st "START $n $s $* $extra"; ( cd $R/round2/speaker_tiny && nice -n 10 timeout $tl $PY -I $H/scripts/$s "$@" $extra >> $H/logs/$n.log 2>&1 ); local rc=$?
  st "END $n exit=$rc secs=$(( $(date +%s) - t0 )) last: $(grep -E '^step|^done' $H/logs/$n.log | tail -1 | cut -c1-200)"; return $rc
}
stage(){ run "$@"; local rc=$?; if [ $rc -ne 0 ] && [ $rc -ne 124 ] && [ $rc -ne 2 ] && [ $DRY = 0 ]; then st "RETRY $1 after exit=$rc"; sleep 60; run "$@"; fi; }
st "QUEUE pid=$$ dry=$DRY deadline=$(date -d @$DEADLINE '+%F %T')"
if [ $DRY = 0 ]; then
  while pgrep -f "speaker_r9/scripts/train_vocbb9.py --name vpub" > /dev/null; do sleep 60; done
  grep -q "^done" $H/logs/vpub.log || { st "vpub not finished: resuming it"; stage vpub train_vocbb9.py --name vpub --basis mel8 --steps 6000 --lr 5e-5 --lr_d 5e-5 --bs 8 --blur_p 0.5 --keep_at 2000,4000 --save_every 500; }
fi
JA="--public --drop_bad --webval --focus $FOC --gan_w 1 --gan_start 2000 --save_every 500"
stage j9pub train_ac9.py --name j9pub --steps 9000 --bs 16 --lr 1e-3 $JA --joint $VPUB --g_start 3000 --keep_at 4500,6750
stage vint train_vocbb9.py --name vint --basis mel8 --internal --kaggle --init_ck $VPUB --steps 3000 --lr 3e-5 --lr_d 3e-5 --bs 8 --blur_p 0.5 --keep_at 1500 --save_every 500
stage j9int train_ac9.py --name j9int --steps 8000 --bs 16 --lr 1e-3 --drop_bad --webval --kaggle --focus $FOC --gan_w 1 --gan_start 2000 --save_every 500 --joint $VINT --g_start 3000 --keep_at 4000,6000
if [ $DRY = 1 ]; then stage j9pub_x1 train_ac9.py --name j9pub_x1 --steps 3000 --bs 16 --lr 2e-4 $JA --init $XAC --joint $XG --lr_g 3e-5 --lr_d 3e-5; st "DRY DONE"; exit 0; fi
# extension: keep improving the best run (public-safe joint) from its last checkpoint until the deadline
prev=j9pub; n=1
while [ "$(left)" -gt 900 ]; do
  t0=$(date +%s)
  stage j9pub_x$n train_ac9.py --name j9pub_x$n --steps 3000 --bs 16 --lr 2e-4 $JA --init $H/ck/$prev.pt --joint $H/ck/$prev.pt --lr_g 3e-5 --lr_d 3e-5 --keep_at 1500
  if [ -f $H/ck/j9pub_x$n.pt ]; then prev=j9pub_x$n; n=$((n+1)); else st "extension stage left no checkpoint; sleeping 15 min before retry"; sleep 900; fi
done
st "QUEUE END (deadline reached)"
