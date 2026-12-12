"""Listener v6 scorer (frozen; usable as a loss inside speaker training). SAME interface as v4 (round2/listener_v4/scorer.py): forward(wave [B, T] 16 kHz) -> log-probabilities [B, 48]
(0..46 = sounds in sids.json order, 47 = 'not a clean sound'; p(intended) = out.exp()[:, k]; gradients reach the waveform, parameters frozen).
New in v6: `m.verify(wave, k)` -> p(correct) [B] from the per-sound verifier (k = LongTensor of intended sound indices); `m.t_verifier` = {0.10: t, 0.05: t}: p(correct) above t = 'correct'
(thresholds from validation data only; see RESULTS.md for how well they held on the test sets). `m.t_honest` = thresholds for the plain classifier p(intended).
Load: from scorer import load_scorer ; m = load_scorer('listener_v6.pt').cuda().eval()"""
import os, json, torch, torch.nn as nn, torch.nn.functional as F
W = 16000
class Verif(nn.Module):
    def __init__(s, D=2048):
        super().__init__(); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 384), nn.GELU()); s.emb = nn.Embedding(47, 64); s.net = nn.Sequential(nn.Linear(384 + 64 + 5, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, f, lg, k, mu, sd):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        ex = torch.cat([lpk, mx, lpk - mx, lp[:, 47:48], (lp[:, :47] > lpk).float().sum(1, keepdim=True) / 47], 1)
        return s.net(torch.cat([s.f((f - mu) / sd), s.emb(k), ex], 1)).squeeze(1)
class ListenerScorer(nn.Module):
    def __init__(self, ck):
        super().__init__()
        from transformers import AutoModel, AutoConfig
        cfg = dict(ck["hf_config"]); mt = cfg.pop("model_type"); self.enc = AutoModel.from_config(AutoConfig.for_model(mt, **cfg))
        L = self.enc.config.num_hidden_layers + 1; D = self.enc.config.hidden_size
        self.lw = nn.Parameter(torch.zeros(L)); self.att = nn.Linear(D, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * D), nn.Dropout(0.2), nn.Linear(2 * D, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 48))
        st = {k[len("m."):] if k.startswith("m.") else k: v for k, v in ck["state"].items()}; self.load_state_dict(st, strict=False)
        self.sids, self.t_honest, self.t_verifier = ck["sids"], ck.get("t_honest", {}), ck.get("t_verifier", {}); self.meta = {k: ck[k] for k in ck if k not in ("state", "hf_config", "verifier")}
        self.vms = nn.ModuleList()
        if "verifier" in ck:
            for s in ck["verifier"]["states"]: v = Verif(); v.load_state_dict({k: x.float() for k, x in s.items()}); self.vms.append(v)
            self.register_buffer("mu", ck["verifier"]["mu"].float()); self.register_buffer("sd", ck["verifier"]["sd"].float())
        for p in self.parameters(): p.requires_grad = False
        self.enc.config.mask_time_prob = 0.0; self.enc.config.apply_spec_augment = False
    def window(self, wave):
        B, T = wave.shape; x = wave - wave.mean(1, keepdim=True); x = x / (x.std(1, keepdim=True) + 1e-7)
        if T > W:
            e = F.avg_pool1d((x ** 2)[:, None], 8000, stride=160, padding=4000)[:, 0] if T >= 8000 else (x ** 2)
            c = (e.argmax(1) * 160).clamp(min=0); s = (c - W // 2).clamp(min=0); s = torch.minimum(s, torch.full_like(s, T - W))
            x = torch.stack([x[i, s[i]:s[i] + W] for i in range(B)]); lo = torch.zeros(B, dtype=torch.long, device=x.device); hi = lo + W
        else:
            off = (W - T) // 2; x = F.pad(x, (off, W - T - off)); lo = torch.full((B,), off, device=x.device); hi = lo + T
        return x, lo, hi
    def features(self, wave):
        x, lo, hi = self.window(wave); H = torch.stack(self.enc(x, output_hidden_states=True).hidden_states, 0)
        h = (F.softmax(self.lw, 0)[:, None, None, None] * H).sum(0); Fr = h.shape[1]; c = torch.arange(Fr, device=x.device) * 320 + 200
        m = (c[None] >= lo[:, None]) & (c[None] < hi[:, None]); m[m.sum(1) == 0] = True; mf = m.float()[..., None]
        mean = (h * mf).sum(1) / mf.sum(1); a = F.softmax(self.att(h).squeeze(-1).masked_fill(~m, -1e4), 1)[..., None]
        return torch.cat([mean, (h * a).sum(1)], -1)
    def forward(self, wave, lengths=None): return F.log_softmax(self.head(self.features(wave)), -1)
    def verify(self, wave, k):
        f = self.features(wave); lg = self.head(f); return torch.stack([torch.sigmoid(v(f, lg, k, self.mu, self.sd)) for v in self.vms]).mean(0)
def load_scorer(path=None, hf_home=None, device="cpu"):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "listener_v6.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False); return ListenerScorer(ck).to(device).eval()
