"""
Síntesis física de drum samples para Hard Groove.
Todas las funciones devuelven arrays float32 normalizados [-1, 1].
"""
import numpy as np
from scipy.signal import butter, lfilter

SR = 44100


def _edge_fade(sig, fade_in_ms=0.4, fade_out_ms=6.0, sr=SR):
    """
    Declicker: aplica micro-fades raised-cosine en ambos extremos para
    garantizar que el sample empieza y termina EXACTAMENTE en cero.
    Elimina los clicks de discontinuidad al colocar/sumar samples.
    """
    n = len(sig)
    fi = min(int(fade_in_ms  * 0.001 * sr), n // 2)
    fo = min(int(fade_out_ms * 0.001 * sr), n // 2)
    if fi > 0:
        sig[:fi] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fi))
    if fo > 0:
        sig[-fo:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo))
    return sig


def _lp(cutoff, sr=SR, order=4):
    b, a = butter(order, cutoff / (sr / 2), btype='low')
    return b, a


def _hp(cutoff, sr=SR, order=2):
    b, a = butter(order, cutoff / (sr / 2), btype='high')
    return b, a


def _bp(lo, hi, sr=SR, order=4):
    b, a = butter(order, [lo / (sr / 2), hi / (sr / 2)], btype='band')
    return b, a


def kick_909(duration=0.65, pitch_start=190.0, pitch_end=45.0,
             decay=0.38, click_freq=750, drive=1.9,
             sub_amount=0.4, click_amount=0.45, click_decay=120.0, sr=SR):
    """Roland TR-909 kick. Pitch sweep (cuerpo redondo) + sub afinado + click.
    sub_amount: peso del sub limpio. click_amount/click_decay: pegada del ataque."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr

    # Exponential pitch sweep (tone body) — cuerpo redondo
    tau_pitch = 0.032
    pitch = pitch_end + (pitch_start - pitch_end) * np.exp(-t / tau_pitch)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    body = np.sin(phase) * np.exp(-t / decay)

    # Sub bass reinforcement — seno puro EN TONO (sub limpio que se nota)
    sub = np.sin(2 * np.pi * pitch_end * t) * np.exp(-t / (decay * 1.4)) * sub_amount

    # Attack click (pegada del transitorio) — más agudo y corto = ataque potente
    click = np.sin(2 * np.pi * click_freq * t) * np.exp(-t * click_decay) * click_amount

    # Brief attack ramp (1ms) to avoid DC click
    ramp_n = int(0.001 * sr)
    ramp = np.ones(n)
    ramp[:ramp_n] = np.linspace(0, 1, ramp_n)

    sig = (body + sub + click) * ramp
    sig = np.tanh(sig * drive) / np.tanh(drive)

    b, a = _hp(22, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.96
    return _edge_fade(sig, fade_in_ms=0.3, fade_out_ms=8.0).astype(np.float32)


def hihat_closed(duration=0.042, sr=SR):
    """909-style closed hi-hat: metallic noise burst."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr

    noise = np.random.default_rng(42).standard_normal(n)

    # Six detuned square partials (909 topology)
    partials = [6000, 6637, 7804, 8571, 10245, 11875]
    tone = sum(0.15 * np.sign(np.sin(2 * np.pi * f * t)) for f in partials)

    b, a = _hp(5500, sr)
    noise = lfilter(b, a, noise)
    b, a = _lp(15000, sr)
    noise = lfilter(b, a, noise)

    mix = noise * 0.65 + tone * 0.35
    env = np.exp(-t * 200)
    sig = mix * env
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.72
    return _edge_fade(sig, fade_in_ms=0.2, fade_out_ms=2.5).astype(np.float32)


def hihat_open(duration=0.22, sr=SR):
    """909-style open hi-hat: longer metallic decay."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr

    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n)

    partials = [6000, 6637, 7804]
    tone = sum(0.2 * np.sign(np.sin(2 * np.pi * f * t)) for f in partials)

    b, a = _hp(4500, sr)
    noise = lfilter(b, a, noise)

    mix = noise * 0.6 + tone * 0.4
    env = np.exp(-t * 22)

    # Choke ramp off at end
    choke_start = int(0.18 * sr)
    if choke_start < n:
        choke = np.ones(n)
        choke_len = n - choke_start
        choke[choke_start:] = np.linspace(1, 0, choke_len) ** 2
        env *= choke

    sig = mix * env
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.68
    return _edge_fade(sig, fade_in_ms=0.2, fade_out_ms=4.0).astype(np.float32)


def clap_909(duration=0.18, sr=SR):
    """909 clap: three staggered noise bursts + resonant body."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(99)

    def burst(delay_s, decay_rate, amp):
        d = int(delay_s * sr)
        env = np.zeros(n)
        if d < n:
            env[d:] = amp * np.exp(-np.arange(n - d) * decay_rate / sr)
        return rng.standard_normal(n) * env

    noise = burst(0.0, 180, 1.0) + burst(0.006, 140, 0.8) + burst(0.012, 110, 0.6)

    b, a = _bp(700, 9000, sr)
    noise = lfilter(b, a, noise)

    body = np.sin(2 * np.pi * 195 * t) * np.exp(-t * 55) * 0.35

    sig = noise * 0.85 + body
    sig = np.tanh(sig * 2.2) * 0.65
    b, a = _hp(120, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.78
    return _edge_fade(sig, fade_in_ms=0.2, fade_out_ms=4.0).astype(np.float32)


def bass_hit(frequency=55.0, duration=0.28, filter_cutoff=480.0, drive=2.2, sr=SR):
    """Rolling Hard Groove bass: fundamental AFINADO + saw moderado + LP.
    Sin sub-octava (freq/2): esa octava grave a ~27Hz embarraba = sonaba cutre.
    Ahora el peso lo da el fundamental en tono → limpio y profesional."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr

    # Fundamental puro (seno EN TONO) = peso limpio, base del sub
    fund = np.sin(2 * np.pi * frequency * t)

    # Saw moderado (8 armónicos = más redondo, menos fizz) para textura/mordiente
    saw = sum((1 / k) * np.sin(2 * np.pi * frequency * k * t) for k in range(1, 9))
    saw *= (2 / np.pi)

    mix = fund * 0.78 + saw * 0.42
    b, a = _lp(filter_cutoff, sr)
    mix = lfilter(b, a, mix)

    # Envolvente con punch: ataque rápido, decay exponencial
    attack_n = int(0.004 * sr)
    env = np.exp(-t * 5.5)
    env[:attack_n] *= np.linspace(0, 1, attack_n)

    mix *= env
    # Saturación suave (tanh) — calienta sin freír: control de drive más bajo
    mix = np.tanh(mix * drive) / np.tanh(max(drive, 1e-6))
    b, a = _hp(30, sr)
    mix = lfilter(b, a, mix)
    mix = mix / np.max(np.abs(mix) + 1e-10) * 0.88
    return _edge_fade(mix, fade_in_ms=0.5, fade_out_ms=8.0).astype(np.float32)


def perc_industrial(freq_base=260.0, duration=0.13, metallic=0.6, sr=SR):
    """Industrial percussion hit: tonal transient + filtered noise."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(13)

    noise = rng.standard_normal(n)
    b, a = _bp(2200, 9000, sr)
    noise = lfilter(b, a, noise)

    tone = (np.sin(2 * np.pi * freq_base * t) * np.exp(-t * 45) +
            np.sin(2 * np.pi * freq_base * 1.47 * t) * np.exp(-t * 65) * 0.5)

    env = np.exp(-t * 38)
    sig = (noise * metallic + tone * (1 - metallic * 0.3)) * env
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.80
    return _edge_fade(sig, fade_in_ms=0.2, fade_out_ms=4.0).astype(np.float32)


def noise_riser(duration=3.4, f_start=400.0, f_end=11000.0, sr=SR):
    """
    Riser de tensión: ruido con barrido de paso-banda ascendente y swell de
    volumen. Se coloca al final de los 'builds' para empujar hacia el drop.
    Curva exponencial tanto en frecuencia como en amplitud.
    """
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(2025)
    noise = rng.standard_normal(n)

    # Barrido de cutoff: filtro HP variable aproximado por bloques
    sweep = f_start * (f_end / f_start) ** (t / duration)
    out = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        j = min(i + blk, n)
        fc = float(np.clip(sweep[(i + j) // 2], 30, sr / 2 * 0.95))
        b, a = _hp(fc, sr, order=2)
        out[i:j] = lfilter(b, a, noise[i:j])

    # Swell de amplitud exponencial (silencio → fuerte)
    amp = (t / duration) ** 2.2
    out *= amp
    # Ligera modulación tremolo para movimiento
    out *= 1.0 + 0.18 * np.sin(2 * np.pi * 8.0 * t)

    out = out / np.max(np.abs(out) + 1e-10) * 0.85
    return _edge_fade(out, fade_in_ms=8.0, fade_out_ms=3.0).astype(np.float32)
