# Better approaches: what published work does that we do not (2026-12-21)

Research gauntlet for Kamal. Question: three days of training moved the models very little; which published methods give much better results?

How this was made: three research agents read papers, model cards and licence files. A separate critic agent then opened the sources again and checked the numbers, licences and code calls in this file, and read our own logs. The critic ran four rounds (16 objections, then 7, then 1, then none); its required changes are applied below. Claims that could not be confirmed are removed or marked **UNVERIFIED**. The fetch tool returns summaries of pages, so most numbers were read by one agent per source and re-read by the critic; tables were re-read from the PDF or HTML text where it could be extracted. Our own numbers come from `README.md`, `RUNLOG.md` and `round2/`. Hour estimates are guesses.

Words used below:
- **Oracle** = our T2 score "accept at 10% wrong accept" with the threshold picked on T2 itself. The RUNLOG calls it "oracle, optimistic". 68.0, 78.1 and 80.1 are all oracle numbers.

## Short answer

1. **We found no paper that gives a better model for our exact task.** We found no published benchmark for judging or synthesising *isolated* phonics sounds. Published pronunciation scoring is on words and sentences. This is a search result, not proof that none exists.
2. **Published numbers on the nearest tasks are modest, and they cannot be compared directly with ours.** Mispronunciation detection F1 on L2-ARCTIC: 0.610 [S28], 60.44% [S29], 63.04 for the best earlier system in a 2025 table, 69.60 self-reported by that 2025 paper [S30]. Correlation with human phone scores on speechocean762: 0.612 [S26], 0.644 [S27], 0.648 [S24]. These are different metrics on sentence data; they only show that this field has no solved, 95%-accurate recipe to copy.
3. **A bigger encoder helps phone recognition but is not shown to help much on mispronunciation detection.** SUPERB phone error rate falls from 4.75 (wav2vec 2.0 Large) to 3.06 (WavLM Large) [S22]. On detection, Vidal et al. found the upstream model matters much less than the downstream method [S23].
4. **Our own log points at data.** The one large listener gain of the weekend (oracle 68.0 → 76–78) came from adding real "added vowel" negatives to the teacher's training data. The 92 speaker runs (started Friday, alongside the tf5 gain) found no speaker better than Yg9_250. About 30 listener candidates after tf5 (about 20 trained, the rest weight averages) found none that beat td5b on every axis. (They were not worthless: the td6 family cut children's near-miss wrong accepts from 15% to 11–13% at a cost in clean accept, and bake3/bake4 found better takes for 11 sounds, waiting for an ear check.)
5. **So the fixes below are about clips, labels, recordings and measurement, not more training runs.**

## Do first: measurement hygiene (2–3 hours, no training)

The critic's strongest point: our headline numbers are oracle numbers on a test set (T2) that has already been used to choose tf5 and td5b from 20 or more candidates.
- Pick thresholds on validation speakers only (or cross-fitted by speaker), never on T2. Report that number beside the oracle.
- Train two more seeds of tf5 and of td5b once. The spread between seeds is the noise floor; a "gain" smaller than it is not a gain.
- Treat T2 as used. The real-phone set from fix 3 becomes the new frozen test.

## Top 5 fixes, ranked by expected gain per hour of work

| # | Fix | Model | Our work | What it should change | Evidence strength |
|---|---|---|---|---|---|
| 1 | Human audio for the fixed takes: record them; lengthened cut-outs as an experiment | speaker | 1–2 h recording + review; cut-out trial about 1 day | "robotic" and the added vowel, for every sound a person can say purely | practice, not a paper; cut-out route is our inference and needs Kamal's decision |
| 2 | Clean the labels with confident learning plus an independent view; ear-check the test set | listener | about 1 day | a test set we can trust; fewer wrong "correct" clips in training | strong for the method on other data; never tested on pronunciation scoring |
| 3 | Collect real phone recordings through the live demo page | both | 3–4 h build, then days of collecting | a real test set; real training data | strong (Speech Commands was built this way) |
| 4 | Phone-restricted kNN-VC for continuants the cut-outs cannot give | speaker | 4–6 h trial | same-voice takes for l, r, w, y, zh, ng, th, h, v | mechanism only; untested anywhere |
| 5 | Second frozen teacher (HuBERT Large) and ensemble | listener | about 1 day | a few points at most | mixed |

### Fix 1. Human audio for the fixed takes (speaker)

**What published work and practice say**
- We found no paper and no documented product that synthesises isolated English phonemes with neural TTS. Phonics guidance is written for a human saying the sound without an added "uh" [S1] (page could not be re-opened by the critic: UNVERIFIED).
- Zero-shot TTS is not a way out. None of the model pages we read documents isolated-phone or very-short-input behaviour, and several weights are non-commercial: F5-TTS weights CC BY-NC [S2], MaskGCT cc-by-nc-4.0 [S3], XTTS-v2 Coqui Public Model License [S4]. Kokoro-82M is Apache 2.0 [S5], but it failed bare sounds in our own 13-model test.
- Our README already says it (headline finding 3): for the fixed sounds in a recorded voice, clips beat a model, and Plan 0 (ship the teacher's clips) is the baseline every model must beat.

**Route A (recommended, fastest): record them.**
1. One sitting: the teacher, or one adult coached by the teacher, says all 47 sounds, 5 takes each, to the teacher's rulings (continuants 0.65–0.8 s, stops 0.4–0.5 s with a short breathy release, no lead-in). A quiet room and a phone held 20 cm away is enough for a first test.
2. Pick the best take per sound on the usual review page, by ear, with the live take beside it.
3. If one voice other than the recorded person is wanted, convert with fix 4 afterwards.

**Route B (experiment, needs Kamal's decision first): lengthen human cut-outs.**
- Conflict to decide: README headline finding 5 says "A phone cut from joined speech is not a teacher's sound" and keeps VCTK for pretraining and blending only. Route B goes against that rule. It is offered because the material is already on disk: `round2/vctk_cuts/` holds 4,406 human cut-outs, 60 speakers, 42 of 47 sounds, CC BY 4.0, with "No time stretching" applied so far.
- The cut-outs are short: median length per sound is 0.044 to 0.239 s (stops 0.044–0.102 s). Only sounds with a median near 0.16 s or more (m, n, s, z, l and the long vowels except long-oo) can reach 0.65 s inside about a 4x stretch. r, h, y, zh, th, f and sh need 5–6.5x, v 4.3x, ng 4.2x and long-oo 4.6x; expect the first group to fail and leave it to route A or fix 4.
- Steps: take p228 tokens that come before a pause of 150 ms or more; cut the steady middle; lengthen (unvoiced hiss: overlap-add of random 40 ms grains; voiced: looping whole pitch periods with crossfades, or Praat's overlap-add through Parselmouth); cap at 4x; add 15 ms fade-in and 40 ms fade-out. Stops: burst plus breath release, then silence up to the ruling length.
- Select candidates with classifier A (xlsr); judge with something the selector never saw (classifier B and ears), as bake4 did.

**Cheap control (30 minutes).** Render the 47 sounds with espeak-ng phoneme input (a formant synthesiser, runs on ARM). We expect it to sound robotic; it is only there so the review page has a known-bad anchor. This is our suggestion, not from a paper.

**Licence.** Own recordings: ask the speaker for CC0 or CC BY in writing; this is clean-tier. VCTK CC BY 4.0. Parselmouth is GPL v3 or later [S6]: used as an offline tool, only audio ships. Montreal Forced Aligner, if sharper boundaries are wanted: code MIT [S7], english_us_arpa model CC BY 4.0 [S8]; on TIMIT word boundaries within 25 ms it scores 72.8% against 52.7% for WhisperX and 43.5% for MMS [S9]. Whether MFA or Parselmouth install on spark's aarch64 is UNVERIFIED.

**Risk.** Route A: one voice, one room; needs the teacher's ear. Route B: cut-outs carry traces of neighbouring sounds; lengthening can sound buzzy or looped; voiced sounds before a pause are often partly devoiced.

**Test that proves it.** First measure the 47 live stored takes with the independent judge (not the old "75 of 153", which was 51 items x 3 random draws with a different judge). Then a blind ear page, new against live, two listeners. Pass: both listeners prefer the new take on at least 30 of 47 sounds (ties do not count), and the independent tail-vowel count, on the sounds where that check is valid, is at most half the count measured for the live takes.

### Fix 2. Clean the labels; ear-check the test set (listener)

**What published work says**
- Confident learning (Northcutt et al.) finds label errors from out-of-sample predicted probabilities. On CIFAR-10 with 40% synthetic label noise at sparsity 0.6, its best variants reach 86.9–87.2% test accuracy against 57.3% for plain training and 58.1% for Co-Teaching (at sparsity 0 the gap is smaller: 83.9–87.1 against 60.2 and 62.9) [S10]. This is synthetic noise on images.
- Label errors in *test* sets are normal: an average of at least 3.3% across 10 well-known datasets; 1.35% validated in AudioSet's test set [S11].
- cleanlab is Apache-2.0 [S12]. Its audio tutorial uses frozen pretrained speech embeddings, logistic regression and 5-fold cross-validation on a 2,500-clip spoken-digit set, and states that cleanlab is "intended to only be used with out-of-sample predicted probabilities" [S13].
- We found no paper applying confident learning to pronunciation scoring (UNVERIFIED that none exists).

**Why it may fit us (weaker evidence than we would like)**
- Before tf5, the teacher itself accepted 29% of added-vowel and 34% of "muh" clips (RUNLOG 2026-12-19 09:40), and students inherited it.
- Our phone recogniser flags 36% (n = 84) of clean web "correct" consonant clips as ending in a vowel (RUNLOG 2026-12-19). That recogniser is not validated for this, and it also hears a vowel after human th, p and g cut-outs. So the true share of bad "correct" labels is unknown. Finding it out is step 1.

**Recipe (spark; CPU plus one light GPU job for embeddings)**
1. Embeddings must come from a model that never trained on our labels. Use a frozen pretrained encoder (`facebook/hubert-large-ll60k`, Apache-2.0; mean and standard deviation over time of a few middle layers). Do not use tf5 embeddings for the training clips: tf5 was fitted to those labels, so its probabilities are not out-of-sample.
2. Logistic regression with speaker-grouped 5-fold cross-validation gives each clip an out-of-sample probability. Then `cleanlab.filter.find_label_issues(labels, pred_probs, return_indices_ranked_by="self_confidence")`. Run it on the 47-way sound label and on a two-way "pure / added vowel" label.
3. Second, independent view: the wav2vec2-espeak tail-vowel flag (skip it for th, p, g).
4. Ear check, about 1 hour: the top 300 suspects plus 100 clips drawn at random as a control, mixed and unlabelled. Fix, drop, or mark "unclear" (zero weight).
5. T2 alone is too thin for its own 47-way probe (1,037 correct rows, about 22 per sound). So train the probe on the frozen embeddings of the training clips (cross-validated there), apply it to T2, and ear-check the T2 suspects first; keep the ear-checked rows as **T2-ear**. Then ear-check the training suspects. Retrain the teacher, distil one student.

**Licence.** cleanlab Apache-2.0; HuBERT Large Apache-2.0. No new data.

**Risk.** Our noise is systematic (many speakers add the vowel), not random, and confident learning was shown on random-style noise. Cleaning a test set by removing clips a model rejects raises that model's score by arithmetic, so absolute scores before and after cleaning must not be compared.

**Test that proves it.** (a) Method check: listeners call at least twice as large a share of the suspect clips wrong as of the random control clips. If not, stop. (b) Model check: old and new teacher are compared on the same ear-checked set (T2-ear, later the fix 3 set), thresholds from validation speakers; the new teacher must win by more than the seed noise floor, speaker-bootstrap interval above zero, with real "muh" accept still 5% or less.

### Fix 3. Collect real phone recordings through the demo page (listener and speaker)

**What published work says**
- Speech Commands was collected this way: contributors recorded in a browser on their own phone or laptop microphones. Version 2 has 105,829 utterances from 2,618 speakers, CC BY 4.0 [S14]. Models with 9.2k to 321k parameters reach 96.9% to 98.7% on its 12-class task [S15]. With enough real recordings a tiny model is not the limit (whole words, not bare sounds).
- We found no open substitute. The one parallel studio/phone corpus we found, DAPS, is CC BY-NC 4.0 and is read speech [S16]. We found no open set of isolated sounds from children or from phones.
- Synthetic examples help but are not the whole answer. In Korzekwa et al. (word-level errors), a weakly supervised detector trained on simple phoneme-substitution synthetic errors reaches AUC 0.686, and speech-to-speech synthetic errors lift it to 0.749 (GUT Isle corpus, Polish speakers); the 0.528 often quoted is a plain phoneme-recogniser baseline [S17].

**Recipe**
1. Add a "Record for research" mode to phonics-lab (it already opens the microphone). Per sound: play the reference, record two takes, save uncompressed audio at the device's own rate, the device string and a consent tick. Adults only at first. Upload to a private folder on spark.
2. First target: 40 adults x 47 sounds x 2 takes = 3,760 clips.
3. Two listeners label each clip blind: correct, added vowel, wrong sound, letter name. Keep only clips where they agree; log the agreement rate.
4. Split by speaker: 20 speakers are a frozen test set, never trained on and never used to pick a model more than once per release. 20 go to training.
5. Children are the real users. Recording them needs a guardian's written consent and the safeguarding rules; plan it as its own step.

**Licence.** Ask contributors for CC0 or CC BY when they record, so the set is clean-tier.

**Risk.** It costs people's time. Adults are not children, so this set tests the phone channel, not child speech. 20 test speakers give wide intervals. Voice is personal data: store consent with each clip.

**Test that proves it.** Score td5b, X1 and tf5 on the frozen real-phone speakers with their shipped thresholds. This is a measurement, not pass/fail: it tells us whether the simulated-phone numbers were fair. Then a student trained with the 20 training speakers must beat td5b on the frozen 20 by more than the seed noise floor, interval above zero.

### Fix 4. Phone-restricted kNN-VC for continuants (speaker)

**What published work says**
- kNN-VC (Baas, van Niekerk, Kamper 2023) replaces each source frame with the mean of its k = 4 nearest frames from the target speaker's "matching set", on layer 6 of WavLM-Large (one frame per 20 ms), then a HiFi-GAN vocoder; output is 16 kHz. LibriSpeech test-clean: WER 7.36, MOS 4.03, similarity 2.91 (FreeVC: 7.61, 4.07, 2.38). Quality drops with under about 30 s of matching audio [S18]. Code licence is MIT with one unusual extra sentence [S19].
- The follow-ups we read (LinearVC, kNN-TTS) do not restrict the matching set by phone [S20]. We found no paper that does.

**The idea (ours, an inference, untested)**
- Every output frame is an average of matching-set frames. If the matching set for "m" holds only p228's /m/ frames plus silence, a long steady output cannot contain a vowel. The source is any ear-approved human clip (route A recordings, teacher clips); the result is in p228's voice with the source's timing.
- This argument does not hold for stops: a burst is one to three frames, so the four nearest frames include neighbours. Stops are out of scope here.

**Recipe (spark, one light GPU job)**
1. Clone `bshall/knn-vc` at a pinned commit, read `hubconf.py`, and load it from the local folder (`torch.hub.load(<local path>, 'knn_vc', source='local', prematched=True, pretrained=True)`). The weights still download from the project's GitHub releases; record their checksums. Do not run unpinned remote code on the shared box. Use the torch build already working in `.venv-a`.
2. `get_features` on each p228 sentence gives the 20 ms frames. Using the existing alignment, keep frames labelled with the target sound, plus 0.5 s of p228 silence frames. Aim for 30 s or more; for rare sounds pool two similar VCTK voices.
3. `match(query_seq, matching_set, topk=4)` on each approved source clip.
4. Select and judge as in fix 1.

**Licence.** kNN-VC code MIT. WavLM weights: the Hugging Face cards carry no licence tag and link to a licence file that is CC BY-SA 3.0, while the unilm repository licence is MIT: unclear [S21]. We would ship audio, not weights. The source clip decides the tier.

**Risk.** Nobody has published this. The vocoder was trained on running speech and may buzz on long steady sounds. 16 kHz output against a 22.05 kHz live speaker.

**Test that proves it.** 10 continuants (l, r, w, y, zh, ng, th-quiet, th-voiced, h, v) x 3 sources. Pass: both listeners prefer the converted take over the live take on at least 6 of 10 in a blind check. Under 6: stop, do not tune.

### Fix 5. A second frozen teacher and an ensemble (listener)

**What published work says**
- Frozen-feature phone recognition on SUPERB (phone error rate, lower is better): log-mel input 82.01, wav2vec 2.0 Large 4.75, HuBERT Large 3.53, WavLM Base+ 3.92, WavLM Large 3.06 [S22]. (Those are English LibriSpeech models with a light head; our teacher starts from a different, multilingual wav2vec 2.0, so this is a hint, not a like-for-like comparison.)
- Vidal, Riera and Ferrer: a frozen WavLM+ with a linear head trained on mispronunciation labels reaches 1-AUC 0.17 on L2-ARCTIC against 0.29 for a classic GOP system; fine-tuning upstream layers gave "comparable" results; the upstream model "has a much smaller effect than the downstream approach" [S23]. Expect a modest gain.
- Cao et al.'s segmentation-free CTC GOP lifts child mispronunciation AUC on CMU Kids from 0.796 to 0.914 [S24], on sentences. We have not tried that method. Our only related test was a raw CTC posterior on 47 isolated clips (AUC 0.58), so we rank GOP low but cannot rule it out.
- speechocean762 baselines for scale: 0.25 raw GOP, 0.45 GOP features [S25].
- A much smaller student loses accuracy: DistilHuBERT (23.49 M parameters) has phone error rate 16.27 against 5.41 for HuBERT Base [S31]. Our 3 MB student is 2 oracle points under its teacher.

**Recipe (spark, one GPU job)**
1. Run frozen `facebook/hubert-large-ll60k` (Apache-2.0) over every clip once. Do not cache frame-level features: 25 layers x 1,024 numbers x 50 frames a second is about 2.5 MB per second of audio at half precision, too much for 40 GB of RAM. Cache only the mean and standard deviation over time for each of the 25 layers (about 100 KB per clip at half precision, written to a disk memory-map).
2. Head: learned weights over layers, then a small network with the same outputs as tf5. Caching blocks on-the-fly augmentation, so write two fixed augmented copies of each training clip first; note the comparison with tf5 is then not exactly like for like.
3. Average the outputs of tf5 and the new head.
4. Control: average tf5 with a second seed of tf5. Any two models averaged usually gain a little.
5. Only if the new ensemble beats the control, distil a 3 MB student from it.

**Licence.** HuBERT Large Apache-2.0. WavLM Large is an option for a teacher that never ships; its licence is unclear [S21].

**Risk.** The gain may be nil. Our earlier frozen test (one layer of a base model, 55% accept at 10% wrong with optimistic thresholds, `round2/listener/RESULTS.md`) was weak, though with far less data. Do this after fix 2, or the new teacher is fitted to the same noisy labels.

**Test that proves it.** On T2-ear and then the fix 3 set, thresholds from validation speakers: the tf5 + HuBERT ensemble beats the tf5 + tf5-seed control, speaker-bootstrap interval above zero. Otherwise drop it.

## What we are missing, in plain words

1. **Real recordings.** No real phone recordings of the fixed sounds, and no child recordings of isolated sounds. The papers with strong tiny models had thousands of real speakers. We found no open dataset that fills this; we have to record.
2. **Labels we have checked.** We do not know how many "correct" clips are really "muh". One unvalidated recogniser says 36% on one small set. No one has ear-checked these clips.
3. **A human voice for the fixed sounds.** We trained a sentence-TTS model to say bare sounds for 92 runs. We found no published work showing any TTS doing this well. Plan 0 (ship recorded clips) is still not done for all sounds.
4. **An honest test.** Our headline listener numbers use a threshold picked on the test set, and that test set has been used to choose models many times. The listener scores in the README (T2, T1c, g3) and the speaker's 75 of 153 are machine scores. Ear labels exist only from Kamal's single-listener review of the 47 speaker takes (29 correct, 18 wrong) and the teacher's reviews; there is no blind multi-listener ear check on the listener test sets.
5. **A stop rule.** After the tf5 gain, about 30 listener candidates (about 20 trained) and the speaker restarts did not beat the live pair on every axis. When three recipe changes in a row give nothing clear, the next step should be data or measurement, not a fourth recipe.

## Lower priority (weak or no evidence it helps us)

- More Piper/VITS fine-tune runs for the fixed sounds.
- Text-prompted zero-shot TTS for bare sounds (our 13-model test failed; no paper found; several weights are non-commercial).
- Model soups and short fine-tunes of td5b (two gauntlets, a trade-off but no win).
- A bigger student: the student is 2 oracle points under the teacher.
- Child-speech augmentation tricks: on Whisper-small / MyST, speed perturbation, SpecAugment and vocal-tract-length perturbation move WER only from 9.3 to 8.9–9.0 [S33].

## Answers to the four questions, briefly

1. **Isolated sound synthesis.** No published method found; practice is human recordings. Least data and most natural: record (fix 1 route A), then voice conversion if another voice is needed (fix 4). Seed-VC code is GPL-3.0, no weights licence stated, repository archived; OpenVoice is MIT [S32].
2. **Mispronunciation detection.** A pretrained self-supervised encoder plus a small head is the published standard, and our teacher already is one. Numbers are in the short answer and fix 5. Nothing we read suggests a model change alone would take a teacher from 80% accept at 10% wrong to something like 95% at 5%.
3. **Data-centric fixes.** Ear-checked labels (fix 2) and real recordings (fix 3) have the best support.
4. **Fast prototypes.** Reusable open parts: cleanlab (Apache-2.0), kNN-VC (MIT), GOPT (BSD-3-Clause; needs Kaldi only to extract new GOP features) [S34], s3prl (mostly Apache-2.0; some files CC BY-NC) [S35], audiomentations for channel effects (MIT) [S36], Montreal Forced Aligner (MIT).

## Freely licensed checkpoints (licence tag from the Hugging Face API on 2026-12-21)

| Checkpoint | Licence tag | Use for us |
|---|---|---|
| facebook/wav2vec2-xlsr-53-espeak-cv-ft | apache-2.0 | current teacher start; judge |
| facebook/wav2vec2-lv-60-espeak-cv-ft | apache-2.0 | tail-vowel recogniser |
| facebook/wav2vec2-xls-r-300m | apache-2.0 | teacher backbone |
| facebook/hubert-large-ll60k | apache-2.0 | fix 2 embeddings; fix 5 second teacher |
| facebook/hubert-base-ls960 | apache-2.0 | small probe |
| ntu-spml/distilhubert | apache-2.0 | small probe |
| vitouphy/wav2vec2-xls-r-300m-timit-phoneme | apache-2.0 | judge |
| openai/whisper-tiny, -base, -small | apache-2.0 | letter-name check |
| facebook/w2v-bert-2.0 | mit | untested option |
| anyspeech/zipa-small-crctc-300k, zipa-large-crctc-500k | cc-by-4.0 | phone recogniser, untested |
| espnet/powsm | cc-by-4.0 | phone recogniser, untested |
| microsoft/wavlm-base-plus, microsoft/wavlm-large | no tag; unclear (see [S21]) | teacher or tool only |
| facebook/mms-300m | cc-by-nc-4.0 | not for a shippable model |

## Sources

- [S1] Lancashire County Council phonics booklet (UNVERIFIED on re-check, site blocked): https://www.lancashire.gov.uk/media/933477/phonics-booklet.pdf
- [S2] F5-TTS repository README (licence section): https://github.com/SWivid/F5-TTS
- [S3] MaskGCT model card: https://huggingface.co/amphion/MaskGCT
- [S4] XTTS-v2 model card: https://huggingface.co/coqui/XTTS-v2
- [S5] Kokoro-82M model card: https://huggingface.co/hexgrad/Kokoro-82M
- [S6] Parselmouth: https://github.com/YannickJadoul/Parselmouth
- [S7] Montreal Forced Aligner: https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner
- [S8] MFA english_us_arpa v3.0.0: https://mfa-models.readthedocs.io/en/latest/acoustic/English/English%20(US)%20ARPA%20acoustic%20model%20v3_0_0.html
- [S9] Forced-aligner comparison (word boundaries, TIMIT and Buckeye): https://arxiv.org/html/2406.19363v1
- [S10] Northcutt, Jiang, Chuang, "Confident Learning", Table 2: https://ar5iv.labs.arxiv.org/html/1911.00068
- [S11] Northcutt, Athalye, Mueller, "Pervasive Label Errors in Test Sets": https://arxiv.org/abs/2103.14749 and https://ar5iv.labs.arxiv.org/html/2103.14749
- [S12] cleanlab licence: https://raw.githubusercontent.com/cleanlab/cleanlab/master/LICENSE
- [S13] cleanlab audio tutorial: https://docs.cleanlab.ai/stable/tutorials/datalab/audio.html
- [S14] Warden, "Speech Commands": https://arxiv.org/html/1804.03209
- [S15] Kim et al., BC-ResNet: https://arxiv.org/html/2106.04140
- [S16] DAPS dataset: https://zenodo.org/records/4660670
- [S17] Korzekwa et al., "Computer-assisted pronunciation training: speech synthesis is almost all you need": https://arxiv.org/abs/2207.00774
- [S18] Baas, van Niekerk, Kamper, kNN-VC: https://ar5iv.labs.arxiv.org/html/2305.18975
- [S19] kNN-VC licence and README: https://raw.githubusercontent.com/bshall/knn-vc/master/LICENSE and https://github.com/bshall/knn-vc
- [S20] LinearVC: https://arxiv.org/html/2506.01510v1 ; kNN-TTS: https://arxiv.org/html/2408.10771v3
- [S21] WavLM card https://huggingface.co/microsoft/wavlm-large ; https://github.com/microsoft/UniSpeech/blob/main/LICENSE ; https://github.com/microsoft/unilm/blob/master/LICENSE
- [S22] WavLM paper, Table I (SUPERB): https://arxiv.org/html/2110.13900
- [S23] Vidal, Riera, Ferrer, mispronunciation detection with self-supervised models: https://arxiv.org/pdf/2307.16324
- [S24] Cao et al., segmentation-free goodness of pronunciation: https://arxiv.org/html/2507.16838v3
- [S25] speechocean762: https://arxiv.org/abs/2104.01378 and https://www.openslr.org/101/
- [S26] Gong et al., GOPT: https://arxiv.org/html/2205.03432
- [S27] HierTFR, Table 1: https://aclanthology.org/2024.acl-long.95.pdf
- [S28] Xu et al., "Explore wav2vec 2.0 for Mispronunciation Detection", Table 2: https://www.isca-archive.org/interspeech_2021/xu21k_interspeech.pdf
- [S29] Peng et al., fine-tuning wav2vec 2.0 for mispronunciation detection and diagnosis (TIMIT and L2-ARCTIC): https://www.isca-archive.org/interspeech_2021/peng21e_interspeech.html
- [S30] PER-MDD comparison table (baseline rows are as reported by their authors; 69.60 is that paper's own claim): https://arxiv.org/html/2511.20107v1
- [S31] DistilHuBERT: https://arxiv.org/html/2110.01900
- [S32] Seed-VC: https://github.com/Plachtaa/seed-vc ; OpenVoice: https://github.com/myshell-ai/OpenVoice
- [S33] Fan et al., children's ASR benchmark: https://arxiv.org/html/2406.10507v1
- [S34] GOPT repository: https://github.com/YuanGongND/gopt
- [S35] s3prl: https://github.com/s3prl/s3prl
- [S36] audiomentations: https://github.com/iver56/audiomentations
