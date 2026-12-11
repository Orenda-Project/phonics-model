import sys,glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
f=glob.glob(sys.argv[1]+"/lightning_logs/version_0/events*")[0]
ea=EventAccumulator(f,size_guidance={"scalars":0}); ea.Reload()
for tag in ["loss_g","loss_d","train_mel","train_dur","train_kl","val_mel","val_loss","val_dur","val_mos"]:
    if tag in ea.Tags()["scalars"]:
        s=ea.Scalars(tag); print(tag,"n=%d"%len(s),"first step%d=%.4f"%(s[0].step,s[0].value),"last step%d=%.4f"%(s[-1].step,s[-1].value), "min=%.4f"%min(x.value for x in s))
