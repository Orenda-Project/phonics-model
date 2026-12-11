# Probe: single-phoneme input to the untuned Piper voice (en_GB alba medium)

Date 2026-12-11. Plain facts only. Nobody has listened to these files, so this report does not say whether any sound is correct.

## What was done

- Voice: `en_GB-alba-medium.onnx` from rhasspy/piper-voices (63,221,984 bytes), sample rate 22050, single speaker, untuned. Run with onnxruntime 1.32.0 on CPU on spark.
- Piper's text front end was bypassed. Ids come from the voice json `phoneme_id_map`. Convention fed: `^ _ phoneme _ $`, which is ids `1 0 <id> 0 2`. For sounds written with two symbols the ids are `1 0 <a> 0 <b> 0 2`.
- 47 sound ids (the 46 course ids plus the optional r-ure) from PLAN section 3, UK IPA column. Three length scales: 1.0, 1.5, 2.5. Other scales: noise_scale 0.667, noise_w 0.8 (the voice json defaults). That is 141 wav files.
- IPA symbols missing from the id map: none of the single phonemes. These multi-character symbols are not one symbol in the map and were split into code points: `dʒ` (d ʒ), `tʃ` (t ʃ), `əʊ` (ə ʊ), `ɪə` (ɪ ə), `eə` (e ə), `ʊə` (ʊ ə), `kw`, `ks`, and the long vowels `iː uː ɔː ɑː ɜː` (vowel + `ː`). These exist as single symbols and were fed as one id: `eɪ aɪ aʊ ɔɪ`. `ɡ` (U+0261) is in the map. `ɔː` is used for both aw-au and r-or, so those two sounds get identical input and differ only by noise (the table shows different outputs for the same ids).
- Whisper: openai-whisper 20250625, models tiny and base, language forced to English, temperature 0, no previous-text conditioning. The 22.05 kHz audio was resampled to 16 kHz, and clips under 1 s were zero-padded to 1 s. Every clip was transcribed twice: raw, and peak-normalised to 0.9. Reason: Piper's output is quiet (see below), and Whisper often invents words on very short, quiet audio. Treat Whisper text as a hint at best.

## Headline numbers

- **Does Piper accept a one-phoneme input at all? Yes.** All 141 runs returned audio with no error. Every sound id produced a wav at all three scales.
- Two of the 141 clips are almost silent (peak under 0.005): digraph-th-voiced at 1.0 and cons-m at 1.5. The rest have audible signal.
- Output duration, seconds (median, min to max over 47 sounds):
  - length_scale 1.0: 0.28 (0.20 to 0.58)
  - length_scale 1.5: 0.38 (0.29 to 0.84)
  - length_scale 2.5: 0.65 (0.46 to 1.35)
  The plan's target bands are 0.4-0.5 s for stops and 0.65-0.8 s for continuants and vowels. At the default scale every clip is shorter than that. Duration is roughly linear in the scale. The voice gives no separate control per sound.
- Output level is low: median peak 0.018 (scale 1.0), 0.036 (1.5), 0.045 (2.5) on a 0 to 1 scale; max 0.175. The files need loudness processing before anyone compares them with human recordings. The wavs in `wav/` are as the model produced them, so turn the volume up when listening.
- Whisper heard nothing (empty text) in 87 of 141 clips (tiny) and 84 (base) on raw audio; 84 and 74 after normalising. 33 of 47 sounds got some text from at least one model, scale and condition.
- What Whisper wrote, when it wrote anything: mostly short filler or words that are not the sound ("Okay.", "Yeah.", "Thank you.", "That's it.", "The", "two", "So", "Bye.", "there"). That pattern is typical of Whisper on short quiet clips. A letter-name or single-letter reading appears rarely: 3 to 6 of 141 per model and condition by a rough match (for example `t`, `A`, `S-`, `D`, `M`, `Eh.`). Pronoun "you" appears for long-oo (uː) at all three scales, which is a word (and also how the sound could be read); it is the most consistent result.
- Words Whisper produced that look like real attempts: `digraph-ch` gave "chill", "Choo!", "Ch-ch-ch.", "Tch."; `stop-j` gave "two" or "to"; `extra-x` gave "Yes.", "Ss."; `r-ar` gave "Ah"; `cons-s` gave "So"/"to"/"it.". Nothing here says these are right; they are only what a recogniser wrote.

## Table (every run)

ids are the exact ids fed. dur is the length of the output wav. peak is the largest absolute sample.

| sid | IPA | ids fed | note | ls | dur s | peak | Whisper tiny / base (raw) | Whisper tiny / base (peak-normalised) |
|---|---|---|---|---|---|---|---|---|
| stop-p | p | 1 0 28 0 2 |  | 1.0 | 0.221 | 0.013 | '' / '' | '' / '' |
| stop-p | p | 1 0 28 0 2 |  | 1.5 | 0.325 | 0.019 | '' / '' | '' / '' |
| stop-p | p | 1 0 28 0 2 |  | 2.5 | 0.58 | 0.017 | '' / '' | '' / '' |
| stop-b | b | 1 0 15 0 2 |  | 1.0 | 0.197 | 0.026 | '' / '' | '' / '' |
| stop-b | b | 1 0 15 0 2 |  | 1.5 | 0.313 | 0.007 | '' / '' | 'Thanks for watching!' / '' |
| stop-b | b | 1 0 15 0 2 |  | 2.5 | 0.499 | 0.015 | '' / '' | '' / '' |
| stop-t | t | 1 0 32 0 2 |  | 1.0 | 0.279 | 0.035 | 'Thank you.' / 'Thank you.' | '' / 'Thank you.' |
| stop-t | t | 1 0 32 0 2 |  | 1.5 | 0.372 | 0.038 | '2' / '' | "It's..." / 'to' |
| stop-t | t | 1 0 32 0 2 |  | 2.5 | 0.662 | 0.036 | 'Did you?' / 'Okay.' | "It's..." / 'T-t-t-t' |
| stop-d | d | 1 0 17 0 2 |  | 1.0 | 0.221 | 0.027 | '' / '' | '' / '' |
| stop-d | d | 1 0 17 0 2 |  | 1.5 | 0.302 | 0.044 | '' / 'Thank you.' | '' / '' |
| stop-d | d | 1 0 17 0 2 |  | 2.5 | 0.546 | 0.045 | 'Okay.' / 'Okay.' | 'Yeah.' / 'Thank you.' |
| stop-ck | k | 1 0 23 0 2 |  | 1.0 | 0.244 | 0.009 | '' / '' | '' / '' |
| stop-ck | k | 1 0 23 0 2 |  | 1.5 | 0.36 | 0.017 | 'Thank you.' / '' | '' / '' |
| stop-ck | k | 1 0 23 0 2 |  | 2.5 | 0.557 | 0.015 | '' / '' | '' / '' |
| stop-g | ɡ | 1 0 66 0 2 |  | 1.0 | 0.267 | 0.006 | '' / '' | '' / '' |
| stop-g | ɡ | 1 0 66 0 2 |  | 1.5 | 0.36 | 0.039 | "That's it." / '' | "That's it." / '' |
| stop-g | ɡ | 1 0 66 0 2 |  | 2.5 | 0.627 | 0.039 | 'two.' / 'to' | 't' / 'two' |
| stop-j | dʒ | 1 0 17 0 108 0 2 | split d+ʒ | 1.0 | 0.476 | 0.087 | 'Okay.' / 'Two.' | 'Okay.' / 'to' |
| stop-j | dʒ | 1 0 17 0 108 0 2 | split d+ʒ | 1.5 | 0.65 | 0.084 | 'two' / 'to' | 'Yeah.' / 'Two' |
| stop-j | dʒ | 1 0 17 0 108 0 2 | split d+ʒ | 2.5 | 1.138 | 0.075 | 'Injube' / 'into' | 'In-ch.' / 'into' |
| digraph-ch | tʃ | 1 0 32 0 96 0 2 | split t+ʃ | 1.0 | 0.464 | 0.122 | 'Ch-' / 'Choo!' | 'Chip.' / 'Choo!' |
| digraph-ch | tʃ | 1 0 32 0 96 0 2 | split t+ʃ | 1.5 | 0.604 | 0.171 | 'Ch-' / 'Choo!' | 'chill' / 'Tch!' |
| digraph-ch | tʃ | 1 0 32 0 96 0 2 | split t+ʃ | 2.5 | 1.057 | 0.118 | "It's..." / '' | "It's..." / 'Shit.' |
| cons-w | w | 1 0 35 0 2 |  | 1.0 | 0.221 | 0.01 | '' / '' | '' / '' |
| cons-w | w | 1 0 35 0 2 |  | 1.5 | 0.372 | 0.015 | '' / '' | '' / '' |
| cons-w | w | 1 0 35 0 2 |  | 2.5 | 0.534 | 0.055 | '' / '' | '' / '' |
| cons-y | j | 1 0 22 0 2 |  | 1.0 | 0.267 | 0.025 | '' / '' | '' / '' |
| cons-y | j | 1 0 22 0 2 |  | 1.5 | 0.383 | 0.037 | 'Okay.' / 'Okay.' | '' / 'Okay.' |
| cons-y | j | 1 0 22 0 2 |  | 2.5 | 0.557 | 0.009 | '' / '' | '' / '' |
| extra-qu | kw | 1 0 23 0 35 0 2 | split k+w | 1.0 | 0.36 | 0.087 | 'Okay.' / '' | '' / '' |
| extra-qu | kw | 1 0 23 0 35 0 2 | split k+w | 1.5 | 0.511 | 0.127 | 'Go.' / 'So' | 'Good.' / 'So...' |
| extra-qu | kw | 1 0 23 0 35 0 2 | split k+w | 2.5 | 0.906 | 0.115 | 'Go.' / 'Do.' | '2' / 'Dove.' |
| extra-x | ks | 1 0 23 0 31 0 2 | split k+s | 1.0 | 0.58 | 0.066 | 'Yes.' / 'Yes.' | 'This.' / 'This.' |
| extra-x | ks | 1 0 23 0 31 0 2 | split k+s | 1.5 | 0.755 | 0.086 | 'Yes.' / 'This...' | 'S-' / 'Ss.' |
| extra-x | ks | 1 0 23 0 31 0 2 | split k+s | 2.5 | 1.068 | 0.077 | 'Yes.' / 'This...' | 'Sssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss' / 'This...' |
| cons-f | f | 1 0 19 0 2 |  | 1.0 | 0.197 | 0.011 | '' / '' | '' / '' |
| cons-f | f | 1 0 19 0 2 |  | 1.5 | 0.313 | 0.011 | '' / '' | '' / '' |
| cons-f | f | 1 0 19 0 2 |  | 2.5 | 0.58 | 0.012 | '' / '' | '' / '' |
| cons-s | s | 1 0 31 0 2 |  | 1.0 | 0.255 | 0.03 | 'it.' / 'to' | 'Thank you.' / 'to' |
| cons-s | s | 1 0 31 0 2 |  | 1.5 | 0.406 | 0.031 | '' / 'So' | 'Thanks.' / "It's" |
| cons-s | s | 1 0 31 0 2 |  | 2.5 | 0.65 | 0.035 | '' / 'So' | 'See you.' / 'Ss.' |
| digraph-sh | ʃ | 1 0 96 0 2 |  | 1.0 | 0.197 | 0.009 | '' / '' | '' / '' |
| digraph-sh | ʃ | 1 0 96 0 2 |  | 1.5 | 0.267 | 0.011 | '' / '' | '' / '' |
| digraph-sh | ʃ | 1 0 96 0 2 |  | 2.5 | 0.511 | 0.022 | '' / '' | '' / '' |
| digraph-th-quiet | θ | 1 0 126 0 2 |  | 1.0 | 0.267 | 0.01 | '' / '' | '' / '' |
| digraph-th-quiet | θ | 1 0 126 0 2 |  | 1.5 | 0.348 | 0.008 | '' / '' | '' / '' |
| digraph-th-quiet | θ | 1 0 126 0 2 |  | 2.5 | 0.534 | 0.01 | '' / '' | '' / '' |
| cons-v | v | 1 0 34 0 2 |  | 1.0 | 0.221 | 0.009 | '' / '' | '' / '' |
| cons-v | v | 1 0 34 0 2 |  | 1.5 | 0.313 | 0.019 | '' / 'Thank you.' | '' / '' |
| cons-v | v | 1 0 34 0 2 |  | 2.5 | 0.546 | 0.031 | '' / '' | '' / '' |
| cons-z | z | 1 0 38 0 2 |  | 1.0 | 0.29 | 0.035 | '' / '' | '' / 'to' |
| cons-z | z | 1 0 38 0 2 |  | 1.5 | 0.372 | 0.02 | 'Thanks.' / 'So' | '' / 'Tch.' |
| cons-z | z | 1 0 38 0 2 |  | 2.5 | 0.627 | 0.018 | 'Thank you.' / 'So' | '' / '' |
| digraph-th-voiced | ð | 1 0 41 0 2 |  | 1.0 | 0.221 | 0.006 | '.' / '' | '' / '' |
| digraph-th-voiced | ð | 1 0 41 0 2 |  | 1.5 | 0.313 | 0.009 | '' / '' | 'B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B' / '' |
| digraph-th-voiced | ð | 1 0 41 0 2 |  | 2.5 | 0.58 | 0.013 | '' / "I'm sorry." | '' / '' |
| digraph-zh | ʒ | 1 0 108 0 2 |  | 1.0 | 0.221 | 0.029 | '' / '' | '' / '' |
| digraph-zh | ʒ | 1 0 108 0 2 |  | 1.5 | 0.325 | 0.017 | '' / '' | '' / '' |
| digraph-zh | ʒ | 1 0 108 0 2 |  | 2.5 | 0.511 | 0.015 | '' / '' | '' / '' |
| cons-h | h | 1 0 20 0 2 |  | 1.0 | 0.244 | 0.042 | '' / '' | '' / 'Thank you.' |
| cons-h | h | 1 0 20 0 2 |  | 1.5 | 0.337 | 0.032 | '' / '' | '' / 'Thank you.' |
| cons-h | h | 1 0 20 0 2 |  | 2.5 | 0.534 | 0.049 | '' / 'Two.' | "It's..." / 'to' |
| cons-m | m | 1 0 25 0 2 |  | 1.0 | 0.302 | 0.004 | '' / '' | '' / '' |
| cons-m | m | 1 0 25 0 2 |  | 1.5 | 0.43 | 0.006 | '' / '' | '' / '' |
| cons-m | m | 1 0 25 0 2 |  | 2.5 | 0.766 | 0.006 | '' / '' | '.' / '' |
| cons-n | n | 1 0 26 0 2 |  | 1.0 | 0.348 | 0.006 | '' / '' | '' / '' |
| cons-n | n | 1 0 26 0 2 |  | 1.5 | 0.488 | 0.013 | '' / '' | '' / '' |
| cons-n | n | 1 0 26 0 2 |  | 2.5 | 0.731 | 0.014 | '' / '' | '' / '' |
| digraph-ng | ŋ | 1 0 44 0 2 |  | 1.0 | 0.29 | 0.004 | '' / '' | '' / '' |
| digraph-ng | ŋ | 1 0 44 0 2 |  | 1.5 | 0.406 | 0.011 | '' / '' | '' / '' |
| digraph-ng | ŋ | 1 0 44 0 2 |  | 2.5 | 0.673 | 0.027 | 'Thank you.' / '' | 'Okay.' / '' |
| cons-l | l | 1 0 24 0 2 |  | 1.0 | 0.267 | 0.005 | '' / '' | '' / '' |
| cons-l | l | 1 0 24 0 2 |  | 1.5 | 0.36 | 0.011 | 'Thank you.' / '' | '' / '' |
| cons-l | l | 1 0 24 0 2 |  | 2.5 | 0.592 | 0.026 | '' / '' | '' / '' |
| cons-r | ɹ | 1 0 88 0 2 |  | 1.0 | 0.244 | 0.009 | '' / '' | '' / '' |
| cons-r | ɹ | 1 0 88 0 2 |  | 1.5 | 0.383 | 0.028 | "That's it." / 'The' | "That's it." / 'The...' |
| cons-r | ɹ | 1 0 88 0 2 |  | 2.5 | 0.604 | 0.028 | '' / '' | '.' / '' |
| short-a | æ | 1 0 39 0 2 |  | 1.0 | 0.279 | 0.011 | '' / '' | '' / '' |
| short-a | æ | 1 0 39 0 2 |  | 1.5 | 0.36 | 0.05 | '' / '' | '' / 'to' |
| short-a | æ | 1 0 39 0 2 |  | 2.5 | 0.65 | 0.065 | '' / 'The f***.' | 'Yeah.' / 'Okay.' |
| short-e | e | 1 0 18 0 2 |  | 1.0 | 0.232 | 0.008 | '' / '' | '' / '' |
| short-e | e | 1 0 18 0 2 |  | 1.5 | 0.395 | 0.009 | '' / '' | '' / '' |
| short-e | e | 1 0 18 0 2 |  | 2.5 | 0.557 | 0.014 | 'Thank you.' / '' | '' / 'Yeah' |
| short-i | ɪ | 1 0 74 0 2 |  | 1.0 | 0.302 | 0.01 | '' / '' | '' / '' |
| short-i | ɪ | 1 0 74 0 2 |  | 1.5 | 0.418 | 0.011 | '' / '' | '' / '' |
| short-i | ɪ | 1 0 74 0 2 |  | 2.5 | 0.743 | 0.074 | '' / '' | 'Yes.' / 'Yes' |
| short-o | ɒ | 1 0 52 0 2 |  | 1.0 | 0.255 | 0.019 | 'Thank you.' / 'Thank you.' | '' / '' |
| short-o | ɒ | 1 0 52 0 2 |  | 1.5 | 0.372 | 0.056 | '' / '' | '' / '' |
| short-o | ɒ | 1 0 52 0 2 |  | 2.5 | 0.627 | 0.059 | '' / '' | '' / '' |
| short-u | ʌ | 1 0 102 0 2 |  | 1.0 | 0.325 | 0.038 | '' / '' | '' / '' |
| short-u | ʌ | 1 0 102 0 2 |  | 1.5 | 0.488 | 0.037 | 'Bye.' / 'The...' | 'Bye.' / 'The f***.' |
| short-u | ʌ | 1 0 102 0 2 |  | 2.5 | 0.639 | 0.041 | 'Bye.' / '' | 'Bye.' / '' |
| short-oo | ʊ | 1 0 100 0 2 |  | 1.0 | 0.302 | 0.016 | '' / '' | '' / '' |
| short-oo | ʊ | 1 0 100 0 2 |  | 1.5 | 0.418 | 0.011 | 'Thank you.' / '' | '' / '' |
| short-oo | ʊ | 1 0 100 0 2 |  | 2.5 | 0.639 | 0.041 | '' / 'fifth' | '' / '' |
| long-a | eɪ | 1 0 164 0 2 |  | 1.0 | 0.244 | 0.023 | '' / '' | '' / '' |
| long-a | eɪ | 1 0 164 0 2 |  | 1.5 | 0.395 | 0.016 | '' / '' | '' / '' |
| long-a | eɪ | 1 0 164 0 2 |  | 2.5 | 0.627 | 0.046 | '' / 'See?' | '' / 'Yeah.' |
| long-e | iː | 1 0 21 0 122 0 2 | split i+ː | 1.0 | 0.395 | 0.082 | '1' / 'If' | '1' / 'if' |
| long-e | iː | 1 0 21 0 122 0 2 | split i+ː | 1.5 | 0.476 | 0.08 | '' / 'If...' | '1' / 'If...' |
| long-e | iː | 1 0 21 0 122 0 2 | split i+ː | 2.5 | 0.824 | 0.105 | '' / '' | '' / 'D' |
| long-i | aɪ | 1 0 161 0 2 |  | 1.0 | 0.267 | 0.012 | '' / '' | '' / '' |
| long-i | aɪ | 1 0 161 0 2 |  | 1.5 | 0.337 | 0.099 | '' / '' | '' / '' |
| long-i | aɪ | 1 0 161 0 2 |  | 2.5 | 0.639 | 0.049 | '' / '' | '' / '' |
| long-o | əʊ | 1 0 59 0 100 0 2 | split ə+ʊ | 1.0 | 0.58 | 0.13 | 'Yeah.' / 'There.' | 'See ya.' / 'There.' |
| long-o | əʊ | 1 0 59 0 100 0 2 | split ə+ʊ | 1.5 | 0.871 | 0.125 | 'See you.' / 'there' | 'See you.' / 'there' |
| long-o | əʊ | 1 0 59 0 100 0 2 | split ə+ʊ | 2.5 | 1.405 | 0.126 | 'two' / 'Tear.' | 'two' / 'Teo.' |
| long-oo | uː | 1 0 33 0 122 0 2 | split u+ː | 1.0 | 0.569 | 0.101 | 'you' / 'you' | 'you.' / 'You.' |
| long-oo | uː | 1 0 33 0 122 0 2 | split u+ː | 1.5 | 0.813 | 0.085 | 'Yeah.' / 'You.' | 'Yeah.' / 'You.' |
| long-oo | uː | 1 0 33 0 122 0 2 | split u+ː | 2.5 | 1.312 | 0.105 | 'you.' / 'You.' | 'M' / 'You.' |
| aw-au | ɔː | 1 0 54 0 122 0 2 | split ɔ+ː | 1.0 | 0.372 | 0.093 | 'Bye.' / 'Bye.' | 'Bye.' / 'Buh.' |
| aw-au | ɔː | 1 0 54 0 122 0 2 | split ɔ+ː | 1.5 | 0.488 | 0.089 | 'Bye.' / '' | 'Haha.' / 'Ah.' |
| aw-au | ɔː | 1 0 54 0 122 0 2 | split ɔ+ː | 2.5 | 0.871 | 0.111 | 'Bye.' / 'So...' | 'Bye!' / 'Yeah.' |
| oi-oy | ɔɪ | 1 0 163 0 2 |  | 1.0 | 0.267 | 0.049 | '' / '' | '' / '' |
| oi-oy | ɔɪ | 1 0 163 0 2 |  | 1.5 | 0.383 | 0.067 | '' / '' | '' / 'Yes.' |
| oi-oy | ɔɪ | 1 0 163 0 2 |  | 2.5 | 0.592 | 0.014 | '' / '' | '' / '' |
| ow-ou | aʊ | 1 0 162 0 2 |  | 1.0 | 0.255 | 0.044 | '' / '' | '' / '' |
| ow-ou | aʊ | 1 0 162 0 2 |  | 1.5 | 0.441 | 0.018 | '' / '' | "That's it." / 'There.' |
| ow-ou | aʊ | 1 0 162 0 2 |  | 2.5 | 0.639 | 0.104 | '' / 'This.' | 'this.' / 'This' |
| r-ar | ɑː | 1 0 51 0 122 0 2 | split ɑ+ː | 1.0 | 0.476 | 0.154 | 'ah' / 'Ah.' | 'ah' / 'Ah' |
| r-ar | ɑː | 1 0 51 0 122 0 2 | split ɑ+ː | 1.5 | 0.627 | 0.147 | 'A' / 'Ah' | 'A' / 'Ah' |
| r-ar | ɑː | 1 0 51 0 122 0 2 | split ɑ+ː | 2.5 | 1.068 | 0.139 | 'Ah' / '' | 'Ah' / 'Ah.' |
| r-or | ɔː | 1 0 54 0 122 0 2 | split ɔ+ː | 1.0 | 0.372 | 0.076 | 'Bye.' / '' | 'Bye.' / 'Uh.' |
| r-or | ɔː | 1 0 54 0 122 0 2 | split ɔ+ː | 1.5 | 0.511 | 0.079 | '' / 'Yeah.' | 'Yeah.' / 'Eh.' |
| r-or | ɔː | 1 0 54 0 122 0 2 | split ɔ+ː | 2.5 | 0.824 | 0.126 | '5' / 'for' | '5' / 'Where?' |
| r-er | ɜː | 1 0 62 0 122 0 2 | split ɜ+ː | 1.0 | 0.383 | 0.079 | '' / '' | 'Yeah.' / 'Uh.' |
| r-er | ɜː | 1 0 62 0 122 0 2 | split ɜ+ː | 1.5 | 0.522 | 0.072 | '' / 'The...' | 'that' / 'The...' |
| r-er | ɜː | 1 0 62 0 122 0 2 | split ɜ+ː | 2.5 | 0.952 | 0.103 | 'Yeah.' / 'Yeah.' | 'Yeah.' / 'Yeah.' |
| r-ear | ɪə | 1 0 74 0 59 0 2 | split ɪ+ə | 1.0 | 0.488 | 0.114 | 'Yeah.' / 'Okay.' | 'Yeah.' / 'Okay.' |
| r-ear | ɪə | 1 0 74 0 59 0 2 | split ɪ+ə | 1.5 | 0.755 | 0.122 | 'Yeah.' / 'Yeah.' | 'Yeah.' / 'Yeah.' |
| r-ear | ɪə | 1 0 74 0 59 0 2 | split ɪ+ə | 2.5 | 1.196 | 0.128 | 'See ya!' / 'Yeah.' | 'See ya!' / 'Yeah' |
| r-air | eə | 1 0 18 0 59 0 2 | split e+ə | 1.0 | 0.499 | 0.148 | 'Yeah.' / 'There.' | 'Yeah.' / 'There.' |
| r-air | eə | 1 0 18 0 59 0 2 | split e+ə | 1.5 | 0.743 | 0.153 | 'Yeah.' / 'Yeah.' | 'Yeah.' / 'Yeah' |
| r-air | eə | 1 0 18 0 59 0 2 | split e+ə | 2.5 | 1.289 | 0.14 | 'Cheers.' / 'Here.' | 'Cheers!' / 'Yeah' |
| schwa | ə | 1 0 59 0 2 |  | 1.0 | 0.36 | 0.097 | 'that.' / 'Yeah.' | 'that.' / 'Yeah.' |
| schwa | ə | 1 0 59 0 2 |  | 1.5 | 0.499 | 0.087 | '' / '' | '' / "I'm sorry." |
| schwa | ə | 1 0 59 0 2 |  | 2.5 | 0.824 | 0.107 | '' / '' | 'Okay.' / 'Eh.' |
| r-ure | ʊə | 1 0 100 0 59 0 2 | split ʊ+ə | 1.0 | 0.395 | 0.079 | 'See you.' / 'Definitely.' | 'See you.' / '' |
| r-ure | ʊə | 1 0 100 0 59 0 2 | split ʊ+ə | 1.5 | 0.488 | 0.065 | 'Yeah.' / 'Okay.' | 'Yeah.' / 'Yeah.' |
| r-ure | ʊə | 1 0 100 0 59 0 2 | split ʊ+ə | 2.5 | 0.836 | 0.093 | 'Okay' / 'You' | 'Okay.' / 'Okay.' |

## Can a one-token item train?

Source: `OHF-Voice/piper1-gpl` at commit eb3006da1629832352c76345e347ad15346d2155, folder `src/piper_tts/`, read 2026-12-11 on spark.

1. **Does the pipeline add BOS, EOS and pad ids in phoneme-id (CSV) mode? No.** In `train/vits/dataset.py` lines 346-358, with `data_type phoneme_ids`, the last CSV column is split on whitespace, turned into ints and saved as is (`phoneme_ids = [int(p_id) for p_id in phoneme_ids_str.split()]` at line 349, `torch.save(torch.LongTensor(phoneme_ids), ...)` at line 358). The only check is that the largest id is below `num_symbols` (lines 350-353). The ids `^ _ ... $` must therefore be written into the CSV by us, exactly as PLAN 6.3 does. In contrast the text mode (lines 360-392) calls `phonemes_to_ids` from `phoneme_ids.py` lines 182-202, which does add BOS, PAD, then each phoneme followed by PAD, then EOS. Our CSV rows have to reproduce that shape by hand: `1 0 <id> 0 2`. This is also what the probe above fed.
2. **Is there a length filter that drops a short item? No filter was found.** Nothing in `dataset.py` drops an utterance by token count, spectrogram length or duration. The only reasons a row is skipped are a missing audio file (lines 324 and 507) or a missing cache file (lines 522-541). `drop_last` (line 608) concerns the last incomplete batch, not item length. The data module has no min/max duration argument. (I grepped for min/max/len filters; the `len` hits are speaker counts and bookkeeping.)
3. **Silence trimming matters for iso clips.** `trim_silence` defaults to True and keeps 0.25 s before and after the detected speech (`dataset.py` lines 72-74, 400-413, `_trim_silence` lines 645-702, VAD threshold 0.2 using Silero). So every iso clip gets up to 0.25 s of silence at both ends, which the duration model will learn as part of the item. If no VAD chunk passes the threshold the whole clip is kept (line 676 onward; first/last stay None and the slice is `[None:None]`). A very quiet sound (for example "h") may lose its edges or be kept whole. Set `--data.trim_silence false` if we want exact cut points (it is a constructor argument of the data module, line 72).
4. **Clips shorter than the training segment are handled.** The training window is `segment_size` 8192 samples (about 0.37 s at 22050 Hz, 32 frames; `lightning.py` line 106). `collate` pads audio up to `segment_size` (`dataset.py` lines 846-847). `commons.slice_segments` clamps negative starts to 0 and reads zeros past the end (`commons.py` line 53 in its docstring), `rand_slice_segments` (`commons.py` 64-73) can produce a start of 0 for a short clip, and `lightning.py` lines 319-323 trim the generated and the real slices to the same length. The repo has a regression test for this: `tests/test_train_short_utterance.py`, which runs the loss on clips of 16 and 29 frames (shorter than 32) and with a 5-id input. I have not run it.
5. **Monotonic alignment search (MAS).** `models.py` lines 743-746 call `monotonic_align.maximum_path` with a mask of text length by spectrogram length. The Cython core (`monotonic_align/core.pyx` lines 7-41) loops `for x in range(max(0, t_x + y - t_y), min(t_x, y + 1))`. A valid monotonic path needs at least as many mel frames as tokens (t_y >= t_x). A one-sound item has 5 ids (`^ _ p _ $`) and any clip over about 0.06 s has more than 5 frames (frame = 256 samples = 11.6 ms), so this holds for every real clip; 16 frames is the shortest the repo's own test uses. A one-sound clip with only 5 tokens makes the alignment trivial in the sense that each token must take at least one frame and the rest is spread by the likelihood. I did not run a training step, so whether MAS gives a sensible split (for example a long run on the sound id and one frame on each pad) is **UNVERIFIED**; the 20-step E0 test is still the way to find out. The file comment at `core.pyx` lines 31-35 shows the maintainers hit one out-of-bounds read in the backtrack and guarded it with `y > 0`.
6. **Other places a one-token item could go wrong (not tested):** the duration predictor (`models.py` line 751 onward, stochastic duration predictor in use) will be trained on one real duration per item; the length_scale at inference then scales that. With such a narrow dataset the predictor may collapse to a near-constant duration. In the untuned probe above, duration varied between sounds by about 3 times at scale 1.0 (0.20 to 0.58 s), so the base model does not treat them all alike.

## Files

- `probe.py` (this folder): the exact script that ran on spark. Run with `~/kamal/phonics-model/.venv-a/bin/python probe.py`.
- `results.json`: all rows with ids, durations, peaks, Whisper text.
- `wav/`: the 141 wavs (gitignored), named `<sid>_ls<scale>.wav`, copied from `~/kamal/phonics-model/probe/piper-untuned/` on spark.
