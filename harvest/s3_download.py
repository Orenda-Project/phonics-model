"""Step 3: download audio only for ids listed in sources.csv, convert to 22050 Hz mono wav in audio/<id>.wav.
usage: python s3_download.py id ... (run on spark, .venv-h; sources.csv must be present and contain the id)"""
import os, sys, csv, subprocess, time
import imageio_ffmpeg
ff = imageio_ffmpeg.get_ffmpeg_exe()
exe = os.path.join(os.path.dirname(sys.executable), "yt-dlp")
rows = {r["id"]: r for r in csv.DictReader(open("sources.csv"))}
os.makedirs("audio", exist_ok=True)
for vid in sys.argv[1:]:
    assert vid in rows, f"{vid} not in sources.csv: no download"
    if os.path.exists(f"audio/{vid}.wav"): continue
    r = subprocess.run([exe, "-f", "bestaudio", "--no-playlist", "-o", f"audio/{vid}.%(ext)s", rows[vid]["url"]], capture_output=True, text=True)
    fs = [f for f in os.listdir("audio") if f.startswith(vid + ".") and not f.endswith(".wav")]
    if not fs: print(vid, "FAIL", r.stderr[-300:].replace("\n", " ")); time.sleep(10); continue
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", f"audio/{fs[0]}", "-ac", "1", "-ar", "22050", f"audio/{vid}.wav"])
    print(vid, "ok", fs[0]); time.sleep(8)
