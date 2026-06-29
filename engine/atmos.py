"""
Atmósfera, impactos y FX de transición para Hard Groove — los elementos que
cuentan la HISTORIA del track (tensión → impacto → respiración → clímax).

Todos los samplers devuelven float32 mono, declicado y normalizado, para que se
puedan colocar/sumar sin clicks.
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


