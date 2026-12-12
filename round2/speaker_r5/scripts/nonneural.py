"""No-vocoder routes for the copy-synthesis ladder (same information as the tiny model passes to its vocoder: 80-bin mel + F0 + voiced flag).
 griffin_lim(mel): mel -> approximate linear spectrum -> Griffin-Lim phase (60 iterations). Floor reference, not a candidate (iterative, not small/deterministic-fast).
 hnm(mel, f0): harmonic + noise source-filter synthesis (classic vocoder idea; pyworld could not be built on spark: no Python headers, no sudo).
   envelope = mel -> linear spectrum; voiced frames: sum of harmonics k*f0 with envelope amplitudes below ~4 kHz, noise above (cross-fade 2-5 kHz); unvoiced frames: shaped noise.
   Deterministic (fixed seed). Parameters would come from the acoustic model (mel, f0, voiced flag), nothing else."""
import numpy as np, torch, librosa, math
SR, HOP, NFFT = 22050, 256, 1024


def mel_lin(mel_log):  # (80,F) natural log mel magnitude -> (513,F) linear magnitude envelope
    return librosa.feature.inverse.mel_to_stft(np.exp(mel_log), sr=SR, n_fft=NFFT, power=1.0, fmin=0, fmax=11025)


def griffin_lim(mel_log, n=60):
    return librosa.griffinlim(mel_lin(mel_log), n_iter=n, hop_length=HOP, win_length=NFFT, n_fft=NFFT, window="hann", center=True, random_state=0)


def hnm(mel_log, f0hz, voiced, length):
    E = np.maximum(mel_lin(mel_log), 1e-6)            # (513,F)
    Fm = E.shape[1]; fr = np.arange(Fm) * HOP
    t = np.arange(length)
    f0s = np.interp(t, fr, f0hz * voiced / np.maximum(voiced, 1e-9) if False else np.where(voiced > 0.5, f0hz, 0)); vs = np.interp(t, fr, voiced.astype(np.float64))
    # fill f0 in unvoiced stretches with the last voiced value for phase continuity (amplitude is switched off by vs anyway)
    f0f = np.where(f0s > 0, f0s, 0.0); last = 0.0
    for i in range(length):
        if f0f[i] > 0: last = f0f[i]
        elif last > 0: f0f[i] = last
    f0f = np.where(f0f > 0, f0f, 120.0)
    phase = 2 * np.pi * np.cumsum(f0f / SR)
    freqs = np.arange(NFFT // 2 + 1) * SR / NFFT
    y = np.zeros(length)
    nh = int(5000 / max(60, f0hz[voiced > 0.5].min() if (voiced > 0.5).any() else 120)) + 1
    for k in range(1, min(nh, 90) + 1):
        fk = k * f0f; ok = (fk < 5000).astype(np.float64)
        env_k = np.empty(Fm)
        # amplitude = envelope at k*f0 of the nearest frame (interpolate over frames afterwards)
        fk_fr = np.interp(fr, t, fk); env_k = np.array([np.interp(fk_fr[i], freqs, E[:, i]) for i in range(Fm)])
        a = np.interp(t, fr, env_k) / 256.0 * 2.0
        cut = np.clip((5000 - fk) / 3000.0, 0, 1)        # fade out between 2 and 5 kHz
        y += a * cut * ok * np.sin(k * phase)
    y *= vs
    # noise: white noise through the envelope; unvoiced frames full, voiced frames only above the harmonic cut
    rng = np.random.default_rng(0); nz = rng.standard_normal(length + NFFT)
    S = torch.stft(torch.tensor(nz, dtype=torch.float32), NFFT, HOP, NFFT, torch.hann_window(NFFT), return_complex=True)[:, :Fm].numpy()
    S = S / math.sqrt(384.0)                                    # sqrt(sum hann^2)
    vf = np.clip(voiced, 0, 1)[None, :]; band = np.clip((freqs - 2000) / 3000.0, 0, 1)[:, None]
    gain = (1 - vf) + vf * band
    Sn = S * E[:, :S.shape[1]] * gain[:, :S.shape[1]]
    yn = torch.istft(torch.tensor(Sn), NFFT, HOP, NFFT, torch.hann_window(NFFT), length=length).numpy()
    return (y + yn).astype(np.float32)
