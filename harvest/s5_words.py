"""Step 5: Whisper (openai-whisper small.en, GPU) word timestamps for a whole source: example-word cue + word/letter-name rejection.
usage: python s5_words.py ID ...  -> words/ID.json"""
import os, sys, json
import whisper, soundfile as sf, librosa, torch
m = whisper.load_model("small.en", device="cuda", download_root=os.path.expanduser("~/kamal/phonics-model/whisper-cache"))
os.makedirs("words", exist_ok=True)
for vid in sys.argv[1:]:
    if os.path.exists(f"words/{vid}.json") or not os.path.exists(f"audio/{vid}.wav"): continue
    y, sr = sf.read(f"audio/{vid}.wav", dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    r = m.transcribe(y, language="en", word_timestamps=True, condition_on_previous_text=False, fp16=True, temperature=0)
    ws = [{"w": w["word"].strip().lower(), "t0": w["start"], "t1": w["end"], "p": w["probability"]} for s in r["segments"] for w in s["words"]]
    json.dump(ws, open(f"words/{vid}.json", "w")); print(vid, len(ws), "words", flush=True)
