#!/bin/bash
# kills only bake5_* python jobs (by pid) if MemAvailable < 41 GB. Floor is 40.
while true; do a=$(free -g | awk "/Mem:/{print \$7}"); if [ "$a" -lt 41 ]; then for p in $(pgrep -u $(id -u) -f "scripts/bake5_(gen|score)"); do echo "$(date +%T) avail=$a kill $p" >> ~/kamal/phonics-model/round2/speaker_r10/res/bake5/guard.log; kill $p; done; fi; sleep 5; done
