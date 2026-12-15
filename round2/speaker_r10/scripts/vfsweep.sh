cd ~/kamal/phonics-model/round2/speaker_r10; ONX=$1; TAG=$2; SPK=iso_v03
for ns in 0.3 0.7 1.0 1.4; do
 python3 - $ns <<P
import json,sys; ns=float(sys.argv[1]); json.dump({s:{"ns":ns,"nw":0.0,"dur":0.7} for s in ["cons-v","cons-z","digraph-zh","digraph-th-voiced"]}, open("/tmp/vf_$ns.json","w"))
P
 O=res/crit/vf_${TAG}_$ns; mkdir -p $O
 (source ~/kamal/phonics-model/.venv-piper/bin/activate; SETTINGS=/tmp/vf_$ns.json nice -n 15 python scripts/eval10.py $ONX $O $SPK >/dev/null 2>&1)
 bash scripts/score10.sh $O >/dev/null 2>&1
 nice -n 15 ~/kamal/phonics-model/.venv-a/bin/python scripts/critic10.py $O res/crit/r9_ref vf${TAG}$ns >/dev/null 2>&1
 echo "ns=$ns"; awk -F"\t" '$1 ~ /cons-v|cons-z|digraph-zh|digraph-th-voiced/ {print "  ",$1,"v6",$3,"hi6ratio",$7,"hnr_d",$5,"mos",$8}' res/critic_vf${TAG}$ns.tsv
done
