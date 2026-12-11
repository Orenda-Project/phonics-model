#!/bin/bash
# Steps 6-8 for every source that has a plan, in order: label (6), on-screen text (6c, only where a video exists), consistency (6b), write clips (7), stats (8).
cd $HOME/kamal/phonics-model/harvest
PY=$HOME/kamal/phonics-model/.venv-h/bin/python
rm -rf cands clips manifest.jsonl rejects.jsonl
ok=""
for p in plan/*.json; do
  v=$(basename $p .json); m=$($PY -c "import json;print(json.load(open('$p'))['mode'])")
  [ $m = free ] && continue                                   # free mode (W+P only) proved too error-prone: not used
  [ -f segs/$v.json ] && [ -f words/$v.json ] || continue
  $PY s6_label.py $v 2>&1 | grep -E "^[A-Za-z0-9_-]{11} \{" && ok="$ok $v"
done
vids=""; for v in $ok; do ls video/$v.* >/dev/null 2>&1 && vids="$vids $v"; done
[ -n "$vids" ] && $PY s6c_ocr.py $vids 2>&1 | grep "S cue"
$PY s6b_consistency.py 2>&1 | grep centroid
$PY s7_write.py $ok 2>&1 | grep -E "written|Trace|Error"
$PY s8_stats.py | head -n 8
echo LABELS_DONE
