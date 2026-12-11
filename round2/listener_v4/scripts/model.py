"""Listener v4 model: speech encoder (fine-tuned) + learned layer mix + attentive/mean pooling over the clip's frames + MLP head, 48 classes (47 sounds + 'not a clean sound')."""
import os, glob, torch, torch.nn as nn, torch.nn.functional as F
HFS = {"hubert": "facebook/hubert-base-ls960", "wavlm": "microsoft/wavlm-base-plus", "lv60": "facebook/wav2vec2-lv-60-espeak-cv-ft",
       "xlsr": "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "w2v2": "facebook/wav2vec2-base"}
def snapshot(name):
    repo = HFS[name]; key = "models--" + repo.replace("/", "--")
    for root in [os.environ.get("V4_HF", ""), os.path.expanduser("~/kamal/phonics-model/round2/listener_v4/hf_home"), os.path.expanduser("~/kamal/phonics-model/round2/listener/hf_home"),
                 os.path.expanduser("~/kamal/sound-garden-listen/hf_home"), os.path.expanduser("~/.cache/huggingface")]:
        for d in glob.glob(os.path.join(root, "hub", key, "snapshots", "*")):
            if glob.glob(os.path.join(d, "config.json")) and (glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin"))): return d
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, cache_dir=os.path.expanduser("~/kamal/phonics-model/round2/listener_v4/hf_home/hub"), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"] if "espeak" in repo else None)

class Listener(nn.Module):
    def __init__(self, enc="hubert", n_out=48, pretrained=True, mask_p=0.05):
        super().__init__()
        from transformers import AutoModel, AutoConfig
        self.encname = enc
        path = snapshot(enc)
        if pretrained: self.enc = AutoModel.from_pretrained(path, mask_time_prob=mask_p, mask_time_length=4, layerdrop=0.0, apply_spec_augment=mask_p > 0)
        else: self.enc = AutoModel.from_config(AutoConfig.from_pretrained(path))
        self.enc.feature_extractor._freeze_parameters() if hasattr(self.enc, "feature_extractor") else None
        L = self.enc.config.num_hidden_layers + 1; D = self.enc.config.hidden_size
        self.lw = nn.Parameter(torch.zeros(L)); self.att = nn.Linear(D, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * D), nn.Dropout(0.2), nn.Linear(2 * D, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, n_out))
    def forward(self, x, lo=None, hi=None, return_feat=False):
        """x [B, W] normalised and placed in a fixed window; lo/hi = content sample range (None = all). returns logits [B, 48]."""
        out = self.enc(x, output_hidden_states=True)
        H = torch.stack(out.hidden_states, 0).float()                # [L, B, F, D]
        h = (F.softmax(self.lw, 0)[:, None, None, None] * H).sum(0)   # [B, F, D]
        Fr = h.shape[1]; c = torch.arange(Fr, device=x.device) * 320 + 200
        if lo is None: m = torch.ones(x.shape[0], Fr, dtype=torch.bool, device=x.device)
        else:
            m = (c[None] >= lo[:, None]) & (c[None] < hi[:, None]); m[m.sum(1) == 0] = True
        mf = m.float()[..., None]
        mean = (h * mf).sum(1) / mf.sum(1)
        a = self.att(h).squeeze(-1).masked_fill(~m, -1e4); a = F.softmax(a, 1)[..., None]
        att = (h * a).sum(1)
        f = torch.cat([mean, att], -1)
        return (self.head(f), f) if return_feat else self.head(f)
