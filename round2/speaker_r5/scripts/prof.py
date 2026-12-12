import sys, time, torch, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from voc_lib import *
dev = "cuda"; bs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
y = torch.randn(bs, 8192, device=dev) * 0.1; f0 = torch.rand(bs, 2, 33, device=dev); mfe = Mel(80).to(dev)
def T(fn, n=5):
    fn(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t) / n
for a, kw in (("vocos", {}), ("hifi", {}), ("istft", {}), ("mb", {})):
    G = build(a, 80, **kw).to(dev)
    def g():
        yh = fit(G(mfe(y), f0), 8192); yh.sum().backward()
    print(a, "G fwd+bwd", round(T(g), 3), flush=True)
for w in (0.5, 0.25):
    D = Discs(w).to(dev)
    def d():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = D(y)
            l = sum(r[0].float().mean() + sum(f.float().mean() for f in r[1]) for r in o)
        l.backward()
    print("Discs", w, round(T(d), 3), flush=True)
