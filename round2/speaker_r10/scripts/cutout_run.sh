#!/bin/bash
# Gauntlet S launcher: waits until spark shows >= 46 GB available, then runs each argument as one command at nice 10, one after the other.
# usage: cutout_run.sh "cmd1" "cmd2" ...   (run from round2/speaker_r10; log: res/cutout/logs/run.log)
cd ~/kamal/phonics-model/round2/speaker_r10
for c in "$@"; do
  while [ "$(free -g | awk '/Mem:/{print $7}')" -lt 46 ]; do echo "$(date +%T) wait mem" >> res/cutout/logs/run.log; sleep 20; done
  echo "$(date +%T) start: $c" >> res/cutout/logs/run.log; nice -n 10 bash -c "$c"; echo "$(date +%T) end rc=$?" >> res/cutout/logs/run.log
done
