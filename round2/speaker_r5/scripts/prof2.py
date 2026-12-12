import sys, time, torch, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from voc_lib import *
dev = "cuda"; y = torch.randn(16, 8192, device=dev) * 0.1
def T(m, n=5):
    def d():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(y); l = sum(r[0].float().mean() + sum(f.float().mean() for f in r[1]) for r in (o if isinstance(o, list) else [o]))
        l.backward()
    d(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): d()
    torch.cuda.synchronize(); return round((time.time() - t) / n, 3)
for w in (0.5, 0.25):
    print(w, "mpd", T(torch.nn.ModuleList([DP(p, w) for p in (2, 3, 5, 7, 11)]).to(dev).__class__ and (lambda m: (lambda x: [d(x) for d in m]))(None)) if False else "", end="")
    mpd = torch.nn.ModuleList([DP(p, w) for p in (2, 3, 5, 7, 11)]).to(dev); msd = DS(w).to(dev); mrd = torch.nn.ModuleList([DiscR(n, 32) for n in (512, 1024, 2048)]).to(dev)
    class W(torch.nn.Module):
        def __init__(s, ms): super().__init__(); s.ms = ms
        def forward(s, y): return [m(y) for m in s.ms]
    print(" mpd5", T(W(mpd)), "msd1", T(W([msd])), "mrd3", T(W(mrd)))
