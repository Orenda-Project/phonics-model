"""Round 2 listener v3 scorer as a PyTorch module (usable as a frozen loss inside speaker training).
Input : float waveform batch [B, T] at 16 kHz, mono, any gain (it normalises each clip itself). Best length 0.3 to 2.0 s (longer is cut to 2 s by the caller).
        Trimming leading/trailing silence is NOT done inside (not differentiable); the model was trained on trimmed clips and on 30 percent untrimmed clips with up to 0.6 s of silence.
        Optional `lengths` [B] (samples) when a batch is zero-padded. Caution: the encoder's first group-norm sees the padding, so a padded batch differs a little from single clips (max probability change 0.17 in a test); use equal-length batches for exact numbers.
Output: log-probabilities [B, 48]. Classes 0..46 = sounds in `sids` order (round2/listener/sids.json), class 47 = 'not a clean sound' (letter name, added vowel, TTS error).
        p(intended) = out.exp()[:, k]. Gradients flow to the waveform; parameters are frozen (requires_grad False) unless you set train_top=True.
Load  : from scorer import load_scorer ; m = load_scorer('model_real_conv.pt', hf_home='<dir with hf cache>').cuda().eval()
        lp = m(wave16k)   # loss example: -lp[torch.arange(B), k].mean()  or  nn.functional.nll_loss(lp, k)"""
import os, torch, torch.nn as nn
ENCODERS = {"wavlm": "microsoft/wavlm-base-plus", "wav2vec2": "facebook/wav2vec2-base", "hubert": "facebook/hubert-base-ls960"}

class ListenerScorer(nn.Module):
    def __init__(self, enc, layer, heads, sids, t_honest=None, t_low=None, pretrained=True):
        super().__init__()
        from transformers import AutoModel
        self.enc_name, self.layer, self.sids = enc, layer, sids
        m = AutoModel.from_pretrained(ENCODERS[enc])
        m.encoder.layers = m.encoder.layers[:layer]       # we only need hidden state number `layer`
        self.enc = m
        self.heads = nn.ModuleList(); self.mu = nn.ParameterList(); self.sd = nn.ParameterList()
        for h in heads:
            d = h["mu"].shape[1]
            net = nn.Linear(d, 48) if h["kind"] == "lr" else nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 48))
            net.load_state_dict(h["net"]); self.heads.append(net)
            self.mu.append(nn.Parameter(torch.tensor(h["mu"]), requires_grad=False)); self.sd.append(nn.Parameter(torch.tensor(h["sd"]), requires_grad=False))
        self.t_honest, self.t_low = t_honest or {}, t_low
        for p in self.parameters(): p.requires_grad = False
    def forward(self, wave, lengths=None):
        B, T = wave.shape
        if lengths is None: lengths = torch.full((B,), T, device=wave.device)
        mask = (torch.arange(T, device=wave.device)[None] < lengths[:, None]).float()
        n = mask.sum(1, keepdim=True)
        mean = (wave * mask).sum(1, keepdim=True) / n
        var = (((wave - mean) * mask) ** 2).sum(1, keepdim=True) / n
        x = (wave - mean) / (var.sqrt() + 1e-7) * mask
        hs = self.enc(x, output_hidden_states=True).hidden_states[-1] if self.layer > 0 else None   # [B, F, D]
        F = hs.shape[1]
        fl = ((lengths.float() - 400) / 320).floor().clamp(min=1) + 1
        fm = (torch.arange(F, device=wave.device)[None] < fl[:, None].clamp(max=F)).float()[..., None]
        nf = fm.sum(1)
        mu = (hs * fm).sum(1) / nf
        sd = ((((hs - mu[:, None]) * fm) ** 2).sum(1) / (nf - 1).clamp(min=1)).clamp(min=1e-10).sqrt()
        f = torch.cat([mu, sd], -1)
        probs = 0
        for h, m_, s_ in zip(self.heads, self.mu, self.sd):
            probs = probs + torch.softmax(h((f - m_) / s_), -1)
        return torch.log(probs / len(self.heads) + 1e-9)

def load_scorer(path, hf_home=None, device="cpu"):
    if hf_home: os.environ["HF_HOME"] = hf_home
    d = torch.load(path, map_location="cpu", weights_only=False)
    return ListenerScorer(d["enc"], d["layer"], d["heads"], d["sids"], d.get("t_honest"), d.get("t_low")).to(device).eval()
