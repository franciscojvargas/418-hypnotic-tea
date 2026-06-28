"""
Atmósfera, impactos y FX de transición para Hard Groove — los elementos que
cuentan la HISTORIA del track (tensión → impacto → respiración → clímax).

Todos los samplers devuelven float32 mono, declicado y normalizado, igual que
synth_engine.py para que se puedan colocar/sumar sin clicks.
"""
import numpy as np
from scipy.signal import butter, lfilter

SR = 44100


def _edge_fade(sig, fade_in_ms=0.4, fade_out_ms=6.0, sr=SR):
    n = len(sig)
    fi = min(int(fade_in_ms * 0.001 * sr), n // 2)
    fo = min(int(fade_out_ms * 0.001 * sr), n // 2)
    if fi > 0:
        sig[:fi] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fi))
    if fo > 0:
        sig[-fo:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo))
    return sig


def _lp(cutoff, sr=SR, order=4):
    return butter(order, cutoff / (sr / 2), btype='low')


def _hp(cutoff, sr=SR, order=2):
    return butter(order, cutoff / (sr / 2), btype='high')


def _bp(lo, hi, sr=SR, order=4):
    return butter(order, [lo / (sr / 2), hi / (sr / 2)], btype='band')


# ─── IMPACTOS — el "golpe" que abre cada drop ────────────────────────────────

def sub_boom(freq=41.0, duration=1.6, pitch_drop=1.0, decay=0.9, drive=1.4, sr=SR):
    """
    Sub puro con caída de tono: el "boom" que ancla el downbeat de un drop.
    Refuerza el sub del kick justo en la entrada → sensación de peso/impacto.
    """
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    # Caída de tono suave (de freq*pitch_drop algo más arriba → freq)
    f = freq + (freq * pitch_drop * 0.6) * np.exp(-t / 0.09)
    phase = 2 * np.pi * np.cumsum(f) / sr
    body = np.sin(phase) * np.exp(-t / decay)
    sub = np.sin(2 * np.pi * (freq / 2) * t) * np.exp(-t / (decay * 1.3)) * 0.5
    sig = np.tanh((body + sub) * drive) / np.tanh(drive)
    b, a = _hp(20, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.95
    return _edge_fade(sig, 0.3, 30.0).astype(np.float32)


def rumble_hit(freq=55.0, duration=1.5, decay=0.85, drive=1.3, sr=SR):
    """Sub ESTABLE (sin caída de tono) con cola suave. A diferencia de sub_boom
    (que glissa = wobble cutre al repetir), esto es un sub afinado y constante →
    base de un rumble rodante y profesional cuando se solapan las colas."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    body  = np.sin(2 * np.pi * freq * t)
    body += 0.16 * np.sin(2 * np.pi * 2 * freq * t)   # 2º armónico leve = audible en cajas pequeñas
    env   = np.exp(-t / decay)
    sig   = np.tanh(body * env * drive) / np.tanh(max(drive, 1e-6))
    b, a  = _hp(24, sr)
    sig   = lfilter(b, a, sig)
    sig   = sig / np.max(np.abs(sig) + 1e-10) * 0.95
    return _edge_fade(sig, 1.0, 30.0).astype(np.float32)


def vox_dark(freq=130.0, duration=2.4, vowel=(360.0, 700.0, 1650.0), sr=SR):
    """Vocal OSCURA y atmosférica ('ooh/oh'): saw pobre en armónicos + formantes
    GRAVES + aire soplado + LP + cola larga. Textura, NO un 'aah' cantado/cutre.
    Para chops oscuros estilo techno tribal (Alarico/Dextro/Yanamaste)."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    # Drift de pitch muy leve (humano, no vibrato obvio)
    drift = 1.0 + 0.004 * np.sin(2 * np.pi * 0.7 * t)
    # Saw con POCOS armónicos (8) = más oscuro/redondo que vox_stab (16)
    src = sum((1.0 / k) * np.sin(2 * np.pi * freq * k * t * drift) for k in range(1, 9))
    src *= (2 / np.pi)
    # Formantes graves (oh/ooh)
    out = np.zeros(n)
    for fc, amp in zip(vowel, (1.0, 0.6, 0.28)):
        b, a = _bp(fc * 0.8, fc * 1.22, sr)
        out += lfilter(b, a, src) * amp
    # Aire soplado (breath) determinista, decae rápido
    breath = np.random.RandomState(7).randn(n) * 0.05
    b, a = _bp(1800, 4200, sr)
    breath = lfilter(b, a, breath) * np.exp(-t / (duration * 0.4))
    out += breath
    # Envolvente vocal: ataque lento, cola larga (atmosférico)
    env = np.minimum(1.0, t / 0.07) * np.exp(-t / (duration * 0.7))
    out *= env
    b, a = _lp(2400, sr)                # oscuro (sin agudos chillones)
    out  = lfilter(b, a, out)
    b, a = _hp(85, sr)
    out  = lfilter(b, a, out)
    out  = out / np.max(np.abs(out) + 1e-10) * 0.8
    return _edge_fade(out, 2.0, 18.0).astype(np.float32)


def impact(duration=2.6, tone_freq=110.0, decay=0.7, sr=SR):
    """
    Impacto cinemático: estallido de ruido filtrado + cuerpo tonal grave + cola
    larga. Se coloca en la entrada de los drops grandes para marcar el momento.
    """
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(808)

    # Estallido de ruido de banda ancha que decae rápido (el "crack")
    noise = rng.standard_normal(n)
    b, a = _bp(180, 6000, sr)
    noise = lfilter(b, a, noise) * np.exp(-t * 9.0)

    # Cuerpo grave con caída de tono (el "boom")
    f = tone_freq * (0.5 + 0.5 * np.exp(-t / 0.12))
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / decay)
    sub = np.sin(2 * np.pi * (tone_freq / 3) * t) * np.exp(-t / (decay * 1.6)) * 0.6

    sig = noise * 0.5 + body * 0.8 + sub
    sig = np.tanh(sig * 1.5)
    b, a = _hp(24, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.92
    return _edge_fade(sig, 0.3, 60.0).astype(np.float32)


# ─── TRANSICIONES — lo que conecta una sección con la siguiente ──────────────

def downlifter(duration=1.7, f_start=9000.0, f_end=120.0, sr=SR):
    """
    Caída de ruido (lo opuesto al riser): cutoff que DESCIENDE y volumen que
    decae. Se dispara JUSTO DESPUÉS del golpe de un drop → sensación de
    "aterrizaje"/desfogue tras el impacto.
    """
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(555)
    noise = rng.standard_normal(n)

    sweep = f_start * (f_end / f_start) ** (t / duration)
    out = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        j = min(i + blk, n)
        fc = float(np.clip(sweep[(i + j) // 2], 60, sr / 2 * 0.95))
        b, a = _lp(fc, sr)
        out[i:j] = lfilter(b, a, noise[i:j])

    out *= np.exp(-t * 3.2)            # desfogue de volumen
    out = out / np.max(np.abs(out) + 1e-10) * 0.85
    return _edge_fade(out, 2.0, 40.0).astype(np.float32)


def reverse_swell(duration=2.0, f_center=3500.0, sr=SR):
    """
    Swell reverso (tipo cymbal/reverb invertida): brillo que CRECE hasta cortar
    de golpe en el downbeat. Se alinea para terminar justo en la entrada de un
    drop o del breakdown → succión hacia el momento.
    """
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(321)
    noise = rng.standard_normal(n)
    b, a = _bp(f_center * 0.5, f_center * 2.2, sr)
    shimmer = lfilter(b, a, noise)
    # Decaimiento exponencial → al invertir, queda un swell ascendente
    env = np.exp(-t * 2.6)
    sig = shimmer * env
    sig = sig[::-1].copy()            # invertir → crece hacia el final
    sig *= 1.0 + 0.15 * np.sin(2 * np.pi * 6.0 * t)  # leve movimiento
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.80
    return _edge_fade(sig, 30.0, 1.0).astype(np.float32)


# ─── ATMÓSFERA — la cama oscura que sostiene la historia ─────────────────────

def atmos_drone(duration=8.0, root=55.0, intervals=(0, 3, 7, 12),
                cutoff=1400.0, brightness=0.0, sr=SR):
    """
    Pad/drone oscuro en La menor: varias saws detuneadas apiladas en un acorde
    (root + intervalos en semitonos) a través de un LP cálido, con swell lento.
    El movimiento nace del "beating" del detune (sin filtros por bloque).
    `brightness` (0..1) abre el cutoff → permite que el pad "florezca" por sección.
    """
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n)

    for semi in intervals:
        f0 = root * (2.0 ** (semi / 12.0))
        # tres saws ligeramente detuneadas → coro grueso y vivo
        for cents in (-7, 0, 8):
            f = f0 * (2.0 ** (cents / 1200.0))
            saw = sum((1.0 / k) * np.sin(2 * np.pi * f * k * t) for k in range(1, 9))
            sig += saw * (2 / np.pi)

    sig /= (len(intervals) * 3)

    fc = float(np.clip(cutoff * (1.0 + brightness), 200, sr / 2 * 0.9))
    b, a = _lp(fc, sr)
    sig = lfilter(b, a, sig)

    # Swell lento de entrada/salida (raised-cosine) → respira, no entra plano
    swell = np.ones(n)
    ramp = int(min(0.45, duration * 0.35) * sr)
    if ramp > 0:
        swell[:ramp] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
        swell[-ramp:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, ramp))
    # tremolo lento muy suave para que "viva"
    sig *= swell * (1.0 + 0.08 * np.sin(2 * np.pi * 0.12 * t))

    b, a = _hp(40, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.85
    return _edge_fade(sig, 12.0, 18.0).astype(np.float32)


# ─── PERCUSIÓN EXTRA — más vida al groove ────────────────────────────────────

def shaker(duration=0.055, tilt=0.0, sr=SR):
    """Shaker/ruido agudo y corto para añadir 16ths de energía al groove."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(int(404 + tilt * 100))
    noise = rng.standard_normal(n)
    b, a = _hp(6500 + tilt * 1500, sr)
    noise = lfilter(b, a, noise)
    shape = np.clip(0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n)), 0.0, 1.0)
    env = np.exp(-t * 130) * shape ** 0.3
    sig = noise * env
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.55
    return _edge_fade(sig, 0.3, 2.0).astype(np.float32)


def rim(duration=0.05, freq=420.0, sr=SR):
    """Rim/click tonal corto: acento seco que rellena el offbeat."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    tone = (np.sin(2 * np.pi * freq * t) +
            0.6 * np.sin(2 * np.pi * freq * 2.7 * t))
    sig = tone * np.exp(-t * 90)
    b, a = _hp(300, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.6
    return _edge_fade(sig, 0.2, 2.0).astype(np.float32)


# ─── EAR-CANDY PUNTUAL — variedad y momentos "profesionales" ─────────────────

def crash(duration=1.9, bright=1.0, sr=SR):
    """Platillo crash: lavado de ruido brillante con cola larga. Marca la
    entrada de un drop (el 'splash' clásico que abre la sección)."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(606)
    noise = rng.standard_normal(n)
    b, a = _hp(2500 * bright, sr)
    noise = lfilter(b, a, noise)
    # parciales metálicos inarmónicos para timbre de platillo
    partials = [3400, 4730, 6210, 8400, 11200]
    tone = sum(0.08 * np.sin(2 * np.pi * f * t) for f in partials)
    sig = (noise * 0.85 + tone) * np.exp(-t * 2.4)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.82
    return _edge_fade(sig, 0.3, 30.0).astype(np.float32)


def ride(duration=0.42, sr=SR):
    """Ride/ping metálico con cuerpo tonal: aire rítmico en el pico (variedad
    frente al hat cerrado)."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(707)
    noise = rng.standard_normal(n)
    b, a = _bp(4000, 11000, sr)
    noise = lfilter(b, a, noise)
    ping = (np.sin(2 * np.pi * 520 * t) + 0.5 * np.sin(2 * np.pi * 1380 * t))
    ping *= np.exp(-t * 40)
    sig = noise * np.exp(-t * 16) * 0.6 + ping * 0.5
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.6
    return _edge_fade(sig, 0.2, 4.0).astype(np.float32)


def tom(freq=160.0, duration=0.34, sr=SR):
    """Tom tonal con caída de pitch: para fills que anuncian un cambio de
    sección (el 'redoble' antes del drop)."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    f = freq * (1.0 + 0.5 * np.exp(-t / 0.05))           # leve caída de tono
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 9.0)
    rng = np.random.default_rng(int(freq))
    click = rng.standard_normal(n) * np.exp(-t * 120) * 0.25
    sig = np.tanh((body + click) * 1.3)
    b, a = _hp(50, sr)
    sig = lfilter(b, a, sig)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.85
    return _edge_fade(sig, 0.3, 6.0).astype(np.float32)


def snare(duration=0.16, sr=SR):
    """Caja seca (cuerpo + ruido): munición para los rolls/redobles de build."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(909)
    noise = rng.standard_normal(n)
    b, a = _bp(1500, 8000, sr)
    noise = lfilter(b, a, noise)
    body = (np.sin(2 * np.pi * 185 * t) + np.sin(2 * np.pi * 278 * t) * 0.6)
    sig = (noise * 0.7 + body * 0.5) * np.exp(-t * 32)
    sig = np.tanh(sig * 1.4)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.78
    return _edge_fade(sig, 0.2, 3.0).astype(np.float32)


def zap(freq_start=1800.0, freq_end=260.0, duration=0.18, sr=SR):
    """Zap/láser descendente: acento sintético puntual (ear-candy de transición
    o remate de frase)."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    f = freq_start * (freq_end / freq_start) ** (t / duration)
    sig = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 14)
    sig += 0.3 * np.sin(2 * np.pi * np.cumsum(f * 2) / sr) * np.exp(-t * 20)
    sig = np.tanh(sig * 1.5)
    sig = sig / np.max(np.abs(sig) + 1e-10) * 0.7
    return _edge_fade(sig, 0.4, 4.0).astype(np.float32)


def vox_stab(freq=220.0, duration=0.6, vowel=(700.0, 1150.0, 2600.0), sr=SR):
    """Stab vocal sintético (formantes tipo vocal 'aah'): saw a través de tres
    band-pass de formante + vibrato. Toque humano/emotivo para el breakdown."""
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    vib = 1.0 + 0.012 * np.sin(2 * np.pi * 5.5 * t)       # vibrato leve
    saw = sum((1.0 / k) * np.sin(2 * np.pi * freq * k * t * vib) for k in range(1, 16))
    saw *= (2 / np.pi)
    out = np.zeros(n)
    for fc, amp in zip(vowel, (1.0, 0.7, 0.45)):
        b, a = _bp(fc * 0.85, fc * 1.18, sr)
        out += lfilter(b, a, saw) * amp
    # envolvente con ataque suave y cola (legato vocal)
    env = np.minimum(1.0, t / 0.04) * np.exp(-t / (duration * 0.6))
    out *= env
    b, a = _hp(120, sr)
    out = lfilter(b, a, out)
    out = out / np.max(np.abs(out) + 1e-10) * 0.8
    return _edge_fade(out, 1.0, 12.0).astype(np.float32)
