"""v5 students: log-mel CNN with two heads (47+1-way classifier and a verifier p(correct | clip, intended sound)). Same log-mel features as tiny.py."""
import torch, torch.nn as nn, torch.nn.functional as F
from tiny import *   # SR, logmel_np, fit_window_np, LogMelTorch
def dw(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())
CFG = {"1mb": dict(k=1.0, hid=256), "3mb": dict(k=1.6, hid=384), "5mb": dict(k=2.0, hid=512), "10mb": dict(k=3.0, hid=768), "20mb": dict(k=4.0, hid=1024)}  # 12-18: 10mb (10.4 MB fp32) and 20mb (18.1 MB) students for the capacity test
class Tiny5(nn.Module):
    def __init__(self, k=1.0, hid=256, vh=128):
        super().__init__(); c = [int(round(x * k / 8) * 8) for x in (32, 64, 96, 128, 160, 192)]
        self.stem = nn.Sequential(nn.Conv2d(1, c[0], 3, (2, 1), 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
        st = [(2, 1), (1, 2), (2, 1), (1, 2), (2, 1)]; self.blocks = nn.Sequential(*[dw(c[i], c[i + 1], st[i]) for i in range(5)])
        self.fc1 = nn.Sequential(nn.Linear(4 * c[-1], hid), nn.ReLU(), nn.Dropout(0.2)); self.fc2 = nn.Linear(hid, 48)
        self.vemb = nn.Embedding(47, 32); self.vf = nn.Sequential(nn.Linear(hid, vh), nn.ReLU())
        self.vnet = nn.Sequential(nn.Linear(vh + 32 + 4, 128), nn.ReLU(), nn.Linear(128, 1))
    def embed(self, x):
        h = self.blocks(self.stem(x)); h = torch.cat([h.mean(2), h.amax(2)], 1); h = torch.cat([h.mean(2), h.amax(2)], 1); return self.fc1(h)
    def classify(self, e): return self.fc2(e)
    def verify(self, e, lg, k):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        return self.vnet(torch.cat([self.vf(e), self.vemb(k), lpk, mx, lpk - mx, lp[:, 47:48]], 1)).squeeze(1)
    def forward(self, x, k=None):
        e = self.embed(x); lg = self.fc2(e)
        return lg if k is None else (lg, self.verify(e, lg, k))
if __name__ == "__main__":
    for n, c in CFG.items():
        m = Tiny5(**c); p = sum(q.numel() for q in m.parameters()); print(n, p, "params", p * 4 / 1e6, "MB fp32")
