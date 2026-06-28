"""
Herramientas de MOVIMIENTO, AUTOMATIZACIÓN y PROFUNDIDAD para Hard Groove.

El objetivo de este módulo es matar la sensación "estática y lineal":
   1. Automatización  → curvas que evolucionan en el tiempo (breakpoints + LFO).
   2. Ramble / humanize → desorden controlado en timing y velocidad.
   3. Profundidad      → reverb con pre-delay + damping y "throws" automatizados.

Convenciones del estudio: SR=44100, todo numpy float64, mono o por canal.
Usa un RNG sembrado para que los renders sean REPRODUCIBLES.
"""
import numpy as np
from scipy.signal import lfilter

SR = 44100


# ─── RNG reproducible ─────────────────────────────────────────────────────────

def rng(seed=42):
    """Generador sembrado: mismo seed → mismo 'desorden' en cada render."""
    return np.random.default_rng(seed)


# ─── 1. AUTOMATIZACIÓN: curvas en el tiempo ───────────────────────────────────

def bar_to_sample(bar, bpm=142.0, spb=16, sr=SR):
    step_s = (60.0 / bpm) / 4.0
    return int(bar * spb * step_s * sr)


def breakpoint_env(total_samples, points, bpm=142.0, spb=16, sr=SR, curve='lin'):
    """
    Curva de automatización a partir de puntos (bar, valor).

    points: lista [(bar, valor), ...] ordenada por bar.
    curve : 'lin' interpola lineal; 'exp' interpola en dominio log (suena
            más natural para cutoffs/volúmenes porque el oído es logarítmico).

    Devuelve un array de longitud total_samples listo para multiplicar/usar
    como cutoff sample a sample.

    Ej: automatizar el wet del reverb para que suba en el break:
        wet = breakpoint_env(N, [(16,0.06),(32,0.30),(40,0.06)])
    """
    out = np.empty(total_samples, dtype=np.float64)
    pts = [(bar_to_sample(b, bpm, spb, sr), v) for b, v in points]

    # Extender extremos para cubrir todo el buffer
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < total_samples:
        pts.append((total_samples, pts[-1][1]))

    for (s0, v0), (s1, v1) in zip(pts[:-1], pts[1:]):
        s0 = max(0, min(s0, total_samples))
        s1 = max(0, min(s1, total_samples))
        if s1 <= s0:
            continue
        if curve == 'exp':
            lv = np.linspace(np.log(max(v0, 1e-6)), np.log(max(v1, 1e-6)), s1 - s0)
            out[s0:s1] = np.exp(lv)
        else:
            out[s0:s1] = np.linspace(v0, v1, s1 - s0)
    return out


def lfo(total_samples, rate_bars=4.0, depth=1.0, center=0.0,
        shape='sine', phase=0.0, bpm=142.0, sr=SR):
    """
    LFO tempo-sincronizado. rate_bars = nº de compases por ciclo
    (4.0 = un ciclo cada 4 compases; 0.25 = 4 ciclos por compás).

    Devuelve center + depth * forma(t), en [center-depth, center+depth].
    Úsalo para barridos lentos de filtro, paneo, o tremolo del acid.
    """
    bar_s   = (60.0 / bpm) * 4.0
    period  = rate_bars * bar_s
    t       = np.arange(total_samples) / sr
    ph      = 2 * np.pi * (t / period) + phase
    if shape == 'sine':
        w = np.sin(ph)
    elif shape == 'tri':
        w = 2.0 / np.pi * np.arcsin(np.sin(ph))
    elif shape == 'saw':           # rampa ascendente (0→1) por ciclo
        w = 2.0 * (ph / (2 * np.pi) % 1.0) - 1.0
    elif shape == 'ramp_down':
        w = 1.0 - 2.0 * (ph / (2 * np.pi) % 1.0)
    else:
        w = np.sin(ph)
    return center + depth * w


def apply_curve(signal, curve):
    """Multiplica una señal por una curva de automatización (mismo length)."""
    n = min(len(signal), len(curve))
    out = signal.astype(np.float64).copy()
    out[:n] *= curve[:n]
    return out.astype(signal.dtype)


# ─── 2. RAMBLE / HUMANIZE: desorden controlado ────────────────────────────────

def humanize_pos(pos, time_jitter_ms, rng_, sr=SR):
    """Mueve un onset ±jitter ms aleatoriamente. Mata el feel 'machine-gun'."""
    j = (rng_.random() * 2 - 1) * time_jitter_ms * 0.001 * sr
    return int(pos + j)


def humanize_vel(vel, vel_jitter, rng_):
    """Varía la velocidad ±vel_jitter (fracción). 0.12 = ±12 %."""
    return float(vel * (1.0 + (rng_.random() * 2 - 1) * vel_jitter))


def ramble(base_pattern, ghost_prob, rng_, ghost_vel=0.35):
    """
    Genera una variación 'rambling' de un patrón de 16 pasos:
      - mantiene los hits originales,
      - añade ghost notes en pasos vacíos con probabilidad ghost_prob,
      - devuelve lista de (step, velocidad).

    Llámalo CADA compás con el mismo rng_ → cada compás es ligeramente
    distinto pero coherente. Esa es la esencia del groove "vivo".
    """
    hits = []
    for s, on in enumerate(base_pattern):
        if on:
            hits.append((s, 1.0))
        elif rng_.random() < ghost_prob:
            # los ghosts caen mejor en semicorcheas off (impares)
            v = ghost_vel * (1.2 if s % 2 == 1 else 0.8)
            hits.append((s, v))
    return hits


def maybe_drop(prob, rng_):
    """True con probabilidad prob — para 'saltarse' un hit y crear huecos."""
    return rng_.random() < prob


# ─── 3. FILTRO VARIABLE EN EL TIEMPO (barridos) ───────────────────────────────

def _lp_coeffs(cutoff_hz, q, sr=SR):
    w0     = 2 * np.pi * np.clip(cutoff_hz, 20.0, sr / 2 * 0.98) / sr
    alpha  = np.sin(w0) / (2 * np.clip(q, 0.3, 18.0))
    cos_w0 = np.cos(w0)
    b0 = (1 - cos_w0) / 2
    b1 = 1 - cos_w0
    b2 = b0
    a0 = 1 + alpha
    a1 = -2 * cos_w0
    a2 = 1 - alpha
    return (np.array([b0 / a0, b1 / a0, b2 / a0]),
            np.array([1.0, a1 / a0, a2 / a0]))


def moving_lowpass(signal, cutoff_curve, q=1.2, block=256, sr=SR):
    """
    Low-pass resonante con cutoff AUTOMATIZADO (cutoff_curve = array por sample).
    Procesa por bloques recalculando el biquad → barridos suaves de filtro.

    Esta es la herramienta para que el bass/acid "abra" en los builds y
    "cierre" en los breaks. q>2 añade resonancia (el típico barrido acid).
    """
    sig = signal.astype(np.float64)
    n   = len(sig)
    out = np.empty(n, dtype=np.float64)
    zi  = np.zeros(2)
    for s0 in range(0, n, block):
        s1  = min(s0 + block, n)
        c   = float(np.mean(cutoff_curve[s0:s1]))
        b, a = _lp_coeffs(c, q, sr)
        out[s0:s1], zi = lfilter(b, a, sig[s0:s1], zi=zi)
    return out.astype(signal.dtype)


def _hp_coeffs(cutoff_hz, q, sr=SR):
    w0     = 2 * np.pi * np.clip(cutoff_hz, 20.0, sr / 2 * 0.98) / sr
    alpha  = np.sin(w0) / (2 * np.clip(q, 0.3, 18.0))
    cos_w0 = np.cos(w0)
    b0 = (1 + cos_w0) / 2
    b1 = -(1 + cos_w0)
    b2 = b0
    a0 = 1 + alpha
    a1 = -2 * cos_w0
    a2 = 1 - alpha
    return (np.array([b0 / a0, b1 / a0, b2 / a0]),
            np.array([1.0, a1 / a0, a2 / a0]))


def moving_highpass(signal, cutoff_curve, q=0.7, block=256, sr=SR):
    """
    High-pass con cutoff AUTOMATIZADO (gemelo de moving_lowpass).
    Filtro DJ para mezclar de entrada/salida: con cutoff alto recorta los
    graves (el track 'flota'); con cutoff ~20 Hz pasa todo (filtro abierto).
    """
    sig = signal.astype(np.float64)
    n   = len(sig)
    out = np.empty(n, dtype=np.float64)
    zi  = np.zeros(2)
    for s0 in range(0, n, block):
        s1  = min(s0 + block, n)
        c   = float(np.mean(cutoff_curve[s0:s1]))
        b, a = _hp_coeffs(c, q, sr)
        out[s0:s1], zi = lfilter(b, a, sig[s0:s1], zi=zi)
    return out.astype(signal.dtype)


# ─── 4. PROFUNDIDAD: reverb con pre-delay + damping ───────────────────────────

def reverb_space(signal, sr=SR, predelay_ms=18.0, decay=0.42,
                 room=0.55, damping=0.35, wet=0.20):
    """
    Reverb con MÁS profundidad que reverb_plate:
      - pre-delay: separa la fuente de la cola → la fuente suena adelante
        y el espacio detrás (clave para profundidad 3D, no 'lavado').
      - damping: low-pass en la cola → reverb oscura que no ensucia los agudos.
      - combs en proporciones primas + allpass difusor.

    wet puede ser un escalar o una CURVA (array) para automatizar el envío.
    """
    s   = signal.astype(np.float64)
    n   = len(s)
    pre = int(predelay_ms * 0.001 * sr)

    src = np.zeros(n)
    if pre < n:
        src[pre:] = s[:n - pre]
    else:
        src = s.copy()

    comb_ms = [29.7, 37.1, 41.1, 43.7, 47.3, 53.0, 59.1]
    tail = np.zeros(n)
    for d_ms in comb_ms:
        d = int(d_ms * 0.001 * sr * room)
        if d < 1 or d >= n:
            continue
        fb = np.zeros(n)
        fb[d:] = src[:n - d] * decay
        tail += fb / len(comb_ms)

    # Allpass difusor
    apd = int(10.3 * 0.001 * sr)
    if apd < n:
        ap = np.zeros(n)
        ap[apd:] = tail[:n - apd] * 0.7
        tail = tail * 0.3 + ap * 0.5

    # Damping: low-pass de 1er orden en la cola
    if damping > 0:
        alpha = np.exp(-2 * np.pi * (1.0 - damping) * 4000.0 / sr)
        tail = lfilter([1 - alpha], [1.0, -alpha], tail)

    wet_arr = wet if np.isscalar(wet) else wet[:n]
    return (s + tail * wet_arr).astype(signal.dtype)


def reverb_throw(signal, throw_bars, length_bars=2.0, peak_wet=0.5,
                 bpm=142.0, spb=16, sr=SR, **rev):
    """
    'Throw' de reverb: ráfagas de reverb que aparecen en compases concretos
    (típico al final de una frase de 8 compases) y decaen. Da sensación de
    apertura en las transiciones sin lavar todo el track.

    throw_bars: lista de compases donde lanzar el throw (p.ej. [15, 31, 47]).
    """
    n   = len(signal)
    wet_curve = np.zeros(n)
    for b in throw_bars:
        s0 = bar_to_sample(b, bpm, spb, sr)
        s1 = bar_to_sample(b + length_bars, bpm, spb, sr)
        s1 = min(s1, n)
        if s1 <= s0:
            continue
        wet_curve[s0:s1] = np.linspace(peak_wet, 0.0, s1 - s0)
    return reverb_space(signal, sr=sr, wet=wet_curve, **rev)
