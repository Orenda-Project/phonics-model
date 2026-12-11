#!/bin/bash
# download -> segment -> whisper for the given ids (sequential, polite). usage: pipe.sh id ...
cd $HOME/kamal/phonics-model/harvest
PY=$HOME/kamal/phonics-model/.venv-h/bin/python
for id in "$@"; do $PY s3_download.py $id; done
$PY s4_segment.py "$@"
$PY s5_words.py "$@"
echo PIPE_DONE
