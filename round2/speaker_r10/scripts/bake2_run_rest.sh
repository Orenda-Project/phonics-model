cd ~/kamal/phonics-model/round2/speaker_r10; P=/home/taleemabad/kamal/sound-garden-listen/venv/bin/python; N="nice -n 10"
$N $P -I scripts/bake2_pick.py wider_Yg9_p228 --models Yg9_250 --voices vctk_p228
$N $P -I scripts/bake2_pick.py wider_p228_all --voices vctk_p228
$N $P -I scripts/bake2_pick.py wider_any
$N $P -I scripts/bake2_trim.py 12
$N $P -I scripts/bake2_pick.py trim_p228_all --voices vctk_p228 --trimmed
$N $P -I scripts/bake2_pick.py trim_any --trimmed
for d in wider_Yg9_p228 wider_p228_all wider_any trim_p228_all trim_any; do $N $P -I scripts/bake2_audit.py res/bake2/$d $d 2>&1 | tail -n 1; done
echo RESTDONE
