"""Listener v7 tiny scorer (onnxruntime + numpy only; copy with listener_v4_features.py, sids.json, thresholds.json and the .onnx into the app).
   TinyListener(onnx_path, thresholds_json, size_key, target="0.1").judge(wave_16k_mono, sound_id) -> dict(verdict, p_correct, top3, condition, thresholds)
   verdict: "correct" | "not_sure" | "wrong".  Thresholds were fitted on validation data only (see RESULTS.md); every rate in RESULTS.md is a machine score, nobody has listened.
   NOT validated on real phone microphones or real children saying isolated sounds: never use "wrong" to tell a child they are wrong without a human in the loop."""
import json, os, numpy as np, onnxruntime as ort
from listener_v4_features import prepare
HERE = os.path.dirname(os.path.abspath(__file__))
class TinyListener:
    def __init__(self, onnx_path, thresholds_path=None, size_key="3mb", target="0.1"):
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; self.s = ort.InferenceSession(onnx_path, so)
        self.sids = json.load(open(os.path.join(HERE, "sids.json"))); T = json.load(open(thresholds_path or os.path.join(HERE, "thresholds.json")))[f"tiny_{size_key}"]
        self.T, self.target = T, target; self.t_lo = T["t_lo_10pct_of_correct_below"]; self.cfg = T["x"][target]; self.det = np.array(T["detector"]["w"])
    @staticmethod
    def _cond_features(y):
        y = np.asarray(y, np.float32); x = y / (np.abs(y).max() + 1e-9); n = len(x) // 400
        nf = 0.0
        if n >= 3: e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
        S = np.abs(np.fft.rfft(x)) ** 2; ro = float(np.searchsorted(np.cumsum(S) / (S.sum() + 1e-12), 0.95) * 8000.0 / (len(S) - 1))
        return np.array([nf / 20.0, np.log(ro + 100) - 7.0, 1.0])
    def condition(self, wave):
        from listener_v4_features import trim
        return "phone" if 1 / (1 + np.exp(-self._cond_features(trim(wave)) @ self.det)) > 0.5 else "clean"   # same prepped (trimmed) clip as in calibration
    def judge(self, wave, sound):
        k = self.sids.index(sound); lp, pc = self.s.run(None, {"logmel": prepare(wave)[None, None], "sid": np.array([k], np.int64)}); p = float(pc[0]); c = self.condition(wave)
        t = self.cfg["per_sound"][c].get(sound, self.cfg["global_by_condition"][c]); q = np.exp(lp[0])
        return dict(verdict="correct" if p >= t else ("wrong" if p < self.t_lo else "not_sure"), p_correct=p, top3=[self.sids[i] for i in np.argsort(-q[:47])[:3]], condition=c, threshold_correct=t, threshold_wrong=self.t_lo)
