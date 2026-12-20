import os,sys,time
sys.dont_write_bytecode=True
os.environ.update(PHPMIX="0.2",PHNMIX="0.05",PLMIX="0.10",CHILDMIX="0.06",MUHMIX="0.10",AVMIX="0.05",AVCMIX="0.15")
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,"../listener_v7/scripts")
import numpy as np, torch
import ds12
t=time.time(); ds=ds12.build("hil,r2,r3,chk,pcoll,ln7","",print,["work/nnces","work/l2arctic","work/elit"],"all",0.15); print("built",time.time()-t, [type(p).__name__ for p in ds.parts], ds.mix.round(3))
php=[p for p in ds.parts if type(p).__name__=="PHP"][0]; phn=[p for p in ds.parts if type(p).__name__=="PHN"][0]
for P in (php,phn):
    ys=[];
    for k in np.random.choice(len(P),12): w,lo,hi,y=P[int(k)]; ys.append((int(y),w.shape[0],float(w.abs().max())))
    print(type(P).__name__,len(P),ys)
