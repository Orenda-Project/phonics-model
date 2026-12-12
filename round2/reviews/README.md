# Owner reviews of speaker output

Drop the file the listening page downloads here, unchanged: `speaker_<round>_review_<date>.json` (for round 4: `speaker_r4_review_YYYY-MM-DD.json`).
Format: `{"round","date","overall_comment","reviews":[{"sound","model","verdict":"correct|close|wrong","faults":[...],"comment"}]}`.
The next round reads every file in this folder before it changes anything. These are human ears; they outrank every machine score.
Copy the same file to spark: `~/kamal/phonics-model/round2/reviews/`.
