"""Round 2 listener v4 scorer (frozen, usable as a loss inside speaker training). Same interface as round2/listener/scorer.py.
Input : float waveform batch [B, T], 16 kHz mono, any gain (each clip is normalised inside). Best 0.2 to 1.0 s of sound; longer clips are cut to 1.0 s around the loudest part
        (shorter ones are centred in a 1.0 s window with zeros). Because every clip is put in a fixed window, a batch can have any length T and padding does not change results
        the way it did in v3. Trimming long silences first is still better (not differentiable, so the caller does it).
Output: log-probabilities [B, 48]. Classes 0..46 = sounds in `sids.json` order (same as v3), class 47 = 'not a clean sound' (letter name, added vowel, TTS error).
        p(intended) = out.exp()[:, k]. Gradients flow to the waveform; the parameters are frozen.
Load  : from scorer import load_scorer ; m = load_scorer('export/listener_v4.pt').cuda().eval()
        lp = m(wave16k); loss = -lp[torch.arange(B), k].mean()   (or nn.functional.nll_loss(lp, k))
`m.t_honest` = {0.10: t, 0.05: t}: p(intended) above t = 'correct' (thresholds from validation data; see RESULTS.md). `m.sids` = list of the 47 ids."""
import os, json, torch, torch.nn as nn, torch.nn.functional as F
W = 16000

class ListenerScorer(nn.Module):
    def __init__(self, ck):
        super().__init__()
        from transformers import AutoModel, AutoConfig
        cfg = dict(ck["hf_config"]); mt = cfg.pop("model_type")
        self.enc = AutoModel.from_config(AutoConfig.for_model(mt, **cfg))
        L = self.enc.config.num_hidden_layers + 1; D = self.enc.config.hidden_size
        self.lw = nn.Parameter(torch.zeros(L)); self.att = nn.Linear(D, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * D), nn.Dropout(0.2), nn.Linear(2 * D, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 48))
        st = {k[len("m."):] if k.startswith("m.") else k: v for k, v in ck["state"].items()}
        miss = self.load_state_dict(st, strict=False)
        self.sids, self.t_honest, self.meta = ck["sids"], ck.get("t_honest", {}), {k: ck[k] for k in ck if k not in ("state", "hf_config")}
        for p in self.parameters(): p.requires_grad = False
        self.enc.config.mask_time_prob = 0.0; self.enc.config.apply_spec_augment = False
    def window(self, wave):
        B, T = wave.shape
        x = wave - wave.mean(1, keepdim=True); x = x / (x.std(1, keepdim=True) + 1e-7)
        if T > W:   # cut to W around the loudest 0.5 s
            e = F.avg_pool1d((x ** 2)[:, None], 8000, stride=160, padding=4000)[:, 0] if T >= 8000 else (x ** 2)
            c = (e.argmax(1) * 160).clamp(min=0)
            s = (c - W // 2).clamp(min=0); s = torch.minimum(s, torch.full_like(s, T - W))
            x = torch.stack([x[i, s[i]:s[i] + W] for i in range(B)]); lo = torch.zeros(B, dtype=torch.long, device=x.device); hi = lo + W
        else:
            off = (W - T) // 2; x = F.pad(x, (off, W - T - off)); lo = torch.full((B,), off, device=x.device); hi = lo + T
        return x, lo, hi
    def forward(self, wave, lengths=None):
        x, lo, hi = self.window(wave)
        H = torch.stack(self.enc(x, output_hidden_states=True).hidden_states, 0)
        h = (F.softmax(self.lw, 0)[:, None, None, None] * H).sum(0)
        Fr = h.shape[1]; c = torch.arange(Fr, device=x.device) * 320 + 200
        m = (c[None] >= lo[:, None]) & (c[None] < hi[:, None]); m[m.sum(1) == 0] = True; mf = m.float()[..., None]
        mean = (h * mf).sum(1) / mf.sum(1)
        a = F.softmax(self.att(h).squeeze(-1).masked_fill(~m, -1e4), 1)[..., None]
        return F.log_softmax(self.head(torch.cat([mean, (h * a).sum(1)], -1)), -1)

def load_scorer(path=None, hf_home=None, device="cpu"):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "export", "listener_v4.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ListenerScorer(ck).to(device).eval()
