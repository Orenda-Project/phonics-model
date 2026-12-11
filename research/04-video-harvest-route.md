# 04. Harvest route: phonics videos as a dataset (Kamal's idea, 2026-12-11)

Status: reviewed idea, nothing downloaded yet. All numbers here are guesses until a pilot.

## The idea

1. Download phonics videos and shorts to spark, extract the audio.
2. Use the models on spark to find and cut each isolated sound.
3. Add the human teacher clips from Drive and the ReadingCraft clips.
4. Train on the result.

## Verdict

Good for volume and for proving a model can learn isolated sounds at all. Not safe as the only
training data of a model we publish. So we split the data into two tiers.

| Tier | Sources | Used for |
|---|---|---|
| Clean | Our own recordings, Taleemabad's own videos, Creative Commons videos, channels that gave written permission, open corpora | The model we ship and open-source |
| Research | Everything else harvested from video, ReadingCraft clips | Internal experiments only: does it work, how much data is needed, training the sound checker. Weights and clips never leave spark |

Fine-tuning a research-tier model on clean data does not make it clean. The shipped model is trained
from clean-tier data only.

## What is strong in the idea

- Phonics videos are the only large source of teacher-style isolated sounds. Open corpora have none.
- The label is nearly free: the letter is on screen and in the title, so we do not need a model that
  guesses which sound it hears (our best was 58% of 43). We only need to cut and filter.
- Many voices, both accents, real teaching style. Good for a model that must do more than one voice.

## Problems and the fix for each

| Problem | Fix |
|---|---|
| Copyright and platform terms; ReadingCraft is all rights reserved | Two tiers above. Ask channels for permission (short email, most small teachers say yes). Filter YouTube search by Creative Commons licence. Start with Taleemabad's own videos |
| Music, jingles, sound effects under the voice | Voice separation (Demucs) then a noise score; drop clips that stay noisy |
| Many videos teach it wrong ("buh", "puh", letter names, American "ar" in a UK set) | The teacher approves or rejects a whole channel from 20 samples, not every clip. Whisper flags letter names. Class gates (length, vowel tail on v and z) reject the rest |
| Child voices and sung sounds | Keep adult spoken voices only for v1; tag the others, do not train on them |
| Sound said inside a word or chant, not alone | Keep only segments with silence on both sides and length inside the class band |
| Compressed audio (YouTube AAC, about 128 kbps, 44.1 kHz) | Fine for a 22 kHz model. Our own recordings stay the quality anchor |
| Wrong label when the screen and voice disagree | Label from title + on-screen text (OCR) + position in the video; clips where sources disagree go to a "check" pile |

## Pipeline (each step is one script on spark, work in ~/kamal/phonics-model)

1. `sources.csv`: channel or video, accent, licence, tier, permission status. Nothing is downloaded
   that is not in this file.
2. Download audio only (yt-dlp), keep the video id and time codes for every later cut.
3. Separate voice, find speech segments (Silero VAD), keep segments 0.2 to 1.5 s with at least
   0.25 s silence each side.
4. Label each segment from title, captions and on-screen text.
5. Reject: Whisper hears a letter name or a word; length outside the class band; noise score low;
   speaker is a child or singing.
6. Group by speaker (speaker embedding) so each voice is one speaker id.
7. Teacher review by channel: 20 random clips per channel, Correct or Wrong. A channel under
   18 of 20 is dropped whole.
8. Write the dataset: wav + JSON (sound id, IPA, speaker id, accent, source id, time codes, tier).

## Pilot first (1 day)

Three channels, one of them Taleemabad's own. Count clean clips per sound, and how many the
teacher marks Correct. If fewer than 60% of kept clips are Correct, the filters are not good
enough and we fix them before scaling. (60% is a guess.)

## Better or extra ideas

1. Taleemabad's own phonics videos and staff recordings first. We own them, so they are clean tier.
2. Permission emails to 10 to 20 good channels. One yes can give more clean data than a recording day.
3. Still record the small set with the teacher (about 25 minutes). It is the quality anchor and the
   test set. The harvest adds volume, it does not replace the anchor.
4. Use the research tier to train the sound checker (a classifier, never shipped audio). A good
   checker then filters everything else and helps Sound Garden's "listen to the child" feature.
5. Use the research tier to answer "how many takes per sound do we need" before we ask anyone to
   record more.

## Needs Kamal

- Which Taleemabad channels and Drive folders we own outright.
- Go or no-go on downloading third-party videos to spark for internal research.
- Who sends the permission emails, and from which address.
- Consent of the human Drive speaker for training use.
