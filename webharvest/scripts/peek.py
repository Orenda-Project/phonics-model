import sys,os,subprocess,tempfile
sys.path.insert(0,os.path.expanduser("~/kamal/phonics-model/webharvest/scripts"))
import process,soundfile as sf
from faster_whisper import WhisperModel
import librosa
m=WhisperModel("base.en",device="cpu",compute_type="int8")
d=sys.argv[1]
for fn in sys.argv[2:]:
    p=f"{d}/{fn}"; w=tempfile.mktemp(suffix=".wav"); process.conv(p,w)
    y,_=sf.read(w,dtype="float32"); segs=process.segments(y)
    segs2,_=m.transcribe(librosa.resample(y,orig_sr=22050,target_sr=16000),language="en",beam_size=1)
    print(fn[-30:],round(len(y)/22050,2),[(round(a,2),round(b,2)) for a,b in segs],"|"," ".join(s.text for s in segs2))
