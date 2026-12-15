ps -eo pid,args | awk -v r="en_GB-r10$1 " '$2=="python3" && $3=="-m" && index($0,"voice_name " r){print $1}' | sort -n | head -1 | xargs -r kill; echo killed $1
