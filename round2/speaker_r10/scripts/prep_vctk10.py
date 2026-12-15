"""Round 10 data prep: VCTK 0.92 (CC BY 4.0) -> 22.05 kHz wavs + Piper metadata (wav|speaker|phoneme ids).
Labels: espeak-ng en-gb (GPL, offline label making only, not shipped) -> alba phoneme_id_map ids; flag id 251 = "in a word / connected speech".
usage: prep_vctk10.py ZIP OUTDIR NPER   (venv-piper; python -I not used because piper_tts is a venv package)"""
import sys, os, io, json, zipfile, re, numpy as np, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
ZIP, OUT, NPER = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = os.path.expanduser("~/kamal/phonics-model"); WORD = 251
pm = json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json"))["phoneme_id_map"]
os.makedirs(f"{OUT}/wavs", exist_ok=True)
def work(names):
    from piper_tts.phonemize_espeak import EspeakPhonemizer
    from piper_tts.phoneme_ids import phonemes_to_ids
    ph = EspeakPhonemizer(); z = zipfile.ZipFile(ZIP); rows = []
    for fn, tx in names:
        try:
            y, sr = sf.read(io.BytesIO(z.read(fn)), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
            d = len(y) / sr
            if d < 0.8 or d > 9.0: continue
            y = librosa.resample(y, orig_sr=sr, target_sr=22050); y = y / (np.abs(y).max() + 1e-9) * 0.9
            spk = fn.split("/")[-2]; base = os.path.basename(fn).replace("_mic1.flac", "")
            sents = ph.phonemize("en-gb-x-rp", tx.strip()); flat = []
            for s in sents: flat += s + [" "]
            ids = phonemes_to_ids(flat[:-1], pm); ids = ids[:2] + [WORD, 0] + ids[2:]
            sf.write(f"{OUT}/wavs/{base}.wav", y, 22050, subtype="PCM_16"); rows.append((base + ".wav", spk, " ".join(map(str, ids)), d))
        except Exception as e: print("skip", fn, e, flush=True)
    return rows
if __name__ == "__main__":
    z = zipfile.ZipFile(ZIP); nm = z.namelist()
    flac = [n for n in nm if n.endswith("_mic1.flac")]; txt = {n.split("/")[-1][:-4]: n for n in nm if n.startswith("txt/") and n.endswith(".txt")}
    print(len(flac), "mic1 flac", len(txt), "txt", flush=True)
    by = {}
    for n in sorted(flac):
        b = os.path.basename(n)[:-10]
        if b not in txt: continue
        if int(b.split("_")[1]) < 3: continue
        by.setdefault(b.split("_")[0], []).append((n, b))
    jobs = []
    for s, L in by.items():
        for n, b in L[:NPER]: jobs.append((n, z.read(txt[b]).decode("utf8", "ignore")))
    print(len(by), "speakers", len(jobs), "utts", flush=True)
    chunks = [jobs[i::40] for i in range(40)]
    with ProcessPoolExecutor(10) as ex: res = [r for rr in ex.map(work, chunks) for r in rr]
    with open(f"{OUT}/metadata_vctk.csv", "w") as f:
        for w, s, ids, d in sorted(res): f.write(f"{w}|vctk_{s}|{ids}\n")
    print("hours", sum(r[3] for r in res) / 3600, "utts", len(res), "speakers", len({r[1] for r in res}), flush=True)
