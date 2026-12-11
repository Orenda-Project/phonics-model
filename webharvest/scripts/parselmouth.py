"""Minimal stand-in for praat-parselmouth (no aarch64 wheel on spark). Normalised autocorrelation pitch + HNR,
10 ms step, 40 ms window. Only the calls eval/gates.py makes. Numbers approximate Praat's, they are not identical."""
import numpy as np
class _Track:
    def __init__(s,t,f,h): s._t=t; s.selected_array={"frequency":f}; s.values=np.array([h])
    def xs(s): return s._t
class Sound:
    def __init__(s,y,sampling_frequency): s.y=np.asarray(y,float); s.sr=sampling_frequency
    def _an(s,lo,hi,step=0.01,win=0.04):
        sr=s.sr; n=int(win*sr); hop=int(step*sr); y=s.y
        if len(y)<n: y=np.pad(y,(0,n-len(y)))
        lag0=int(sr/hi); lag1=int(sr/lo)
        w=np.hanning(n); acw=np.correlate(w,w,'full')[n-1:]; acw=acw/acw[0]
        ts=[];f0=[];hn=[]
        for st in range(0,len(y)-n+1,hop):
            x=y[st:st+n]; x=x-x.mean(); x=x*w
            ts.append((st+n/2)/sr)
            e=(x*x).sum()
            if e<1e-8: f0.append(0.0); hn.append(-200.0); continue
            ac=np.correlate(x,x,"full")[n-1:]; ac=(ac/ac[0])/np.maximum(acw,1e-3)  # Praat-style window correction
            seg=ac[lag0:lag1+1]
            k=int(np.argmax(seg)); r=float(seg[k])
            r=min(max(r,1e-6),0.999999)
            hn.append(10*np.log10(r/(1-r)))
            f0.append(sr/(lag0+k) if r>0.45 else 0.0)
        return np.array(ts),np.array(f0),np.array(hn)
    def to_pitch_ac(s,time_step,pitch_floor,pitch_ceiling):
        t,f,h=s._an(pitch_floor,pitch_ceiling); return _Track(t,f,h)
    def to_harmonicity_cc(s,time_step,minimum_pitch):
        t,f,h=s._an(minimum_pitch,500); return _Track(t,f,h)
