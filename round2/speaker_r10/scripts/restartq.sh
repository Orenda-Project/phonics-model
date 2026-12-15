cd ~/kamal/phonics-model/round2/speaker_r10
ps -eo pid,args | awk '$2=="python3" && $3=="scripts/queue_overnight.py"{print $1}' | xargs -r kill
sleep 1; setsid nohup nice -n 10 python3 scripts/queue_overnight.py >> logs/queue_overnight.log 2>&1 < /dev/null &
sleep 2; ps -eo pid,args | awk '$2=="python3" && $3=="scripts/queue_overnight.py"{print "queue pid",$1}'
