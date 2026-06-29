"""
418 - hypnotic tea
HARD GROOVE HIPNÓTICO 142 BPM, 160 barras (~4:30) → WAV estéreo 24-bit.
Percusión protagonista + acid monolítico (1 patrón, evoluciona solo por filtro).

Estructura (compases): intro 0-31 / groove-in 32-47 / main 48-79 /
pausa 80-95 (~2:15) / rebuild 96-111 / peak 112-143 / outro 144-159.

Flujo: constantes → samples/síntesis → secuenciación por compás →
procesado por bus + envolventes de energía → mezcla, stems y master.

Uso: venv/bin/python render.py
"""
import os
import numpy as np
import soundfile as sf

from engine.fx import (
    compress, sidechain_compress, reverb_plate, saturate, delay_pingpong,
    eq_low_cut, eq_lp, eq_low_shelf, eq_high_shelf_biquad, eq_mid_boost,
    stereo_width, mono_low_end, limiter_brickwall, soft_clip, fade_in, fade_out
)
from engine.atmos import (sub_boom, reverse_swell, rumble_hit, atmos_drone,
                          shaker, rim, crash, tom, impact)
from engine.automation import (
    rng, humanize_pos, humanize_vel,
    breakpoint_env, lfo, moving_lowpass, moving_highpass, reverb_space
)

RND = rng(42)  # semilla fija → render reproducible

# --- Tempo y rejilla ---------------------------------------------------------
SR     = 44100
BPM    = 142.0
BARS   = 160
SPB    = 16             # steps por compás (semicorcheas, 4/4)
STEP_S = (60.0 / BPM) / 4.0

TOTAL_STEPS   = BARS * SPB
TOTAL_SAMPLES = int(TOTAL_STEPS * STEP_S * SR) + SR  # +1s de cola para reverbs

SWING = 0.525          # >0.5 retrasa los steps impares = swing

def spos(step):
    return int(step * STEP_S * SR)

def spos_sw(step):
    base = step * STEP_S * SR
    if step % 2 == 1:
        base += (SWING - 0.5) * 2.0 * STEP_S * SR
    return int(base)

def place(buf, sample, pos, gain=1.0):
    n = len(sample)
    end = min(pos + n, len(buf))
    if end <= pos:
        return
    buf[pos:end] += sample[:end - pos] * gain

# --- Carga de samples --------------------------------------------------------
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples')

def load_sample(rel_path, peak=0.9, trim_db=-60.0, fade_out_ms=4.0):
    # WAV → mono → resample a SR → recorta silencio final → normaliza → fade anticlic.
    data, sr = sf.read(os.path.join(SAMPLES_DIR, rel_path), dtype='float64')
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        n_out = int(round(len(data) * SR / sr))
        data = np.interp(np.linspace(0, len(data) - 1, n_out),
                         np.arange(len(data)), data)
    if len(data) and trim_db is not None:
        thr = (10 ** (trim_db / 20.0)) * (np.max(np.abs(data)) + 1e-12)
        nz = np.where(np.abs(data) > thr)[0]
        if len(nz):
            data = data[: nz[-1] + 1]
    mx = np.max(np.abs(data)) + 1e-12
    data = data * (peak / mx)
    nf = int(fade_out_ms * 0.001 * SR)
    if 0 < nf < len(data):
        data[-nf:] *= np.linspace(1.0, 0.0, nf)
    return data

def short_tail(sample, keep_ms, fade_ms=6.0):
    # Acorta un sample a keep_ms con fade = versión "cerrada".
    n = int(keep_ms * 0.001 * SR)
    if n >= len(sample):
        return sample.copy()
    out = sample[:n].copy()
    nf = min(int(fade_ms * 0.001 * SR), n)
    out[-nf:] *= np.linspace(1.0, 0.0, nf)
    return out

def load_loop(rel_path, bars=4, peak=0.9):
    # Loop estéreo estirado por interpolación para encajar en `bars` a nuestro BPM.
    data, sr = sf.read(os.path.join(SAMPLES_DIR, rel_path), dtype='float64')
    if data.ndim == 1:
        data = np.column_stack([data, data])
    n_out = int(round(bars * SPB * STEP_S * SR))
    idx   = np.linspace(0, len(data) - 1, n_out)
    L = np.interp(idx, np.arange(len(data)), data[:, 0])
    R = np.interp(idx, np.arange(len(data)), data[:, 1])
    mx = max(np.max(np.abs(L)), np.max(np.abs(R))) + 1e-12
    g  = peak / mx
    return L * g, R * g

def _kick_layers(sample):
    # Sample + sub-thump afinado (punch/peso) + click transitorio (ataque), saturado.
    n = len(sample)
    t = np.arange(n) / SR
    f      = 52.0 + 95.0 * np.exp(-t / 0.018)
    phase  = 2 * np.pi * np.cumsum(f) / SR
    thump  = np.sin(phase) * np.exp(-t / 0.085)
    click  = RND.standard_normal(n) * np.exp(-t / 0.0016)
    click  = eq_low_cut(click, freq=1500)
    out    = sample + thump * 0.55 + click * 0.28
    out    = saturate(out, drive=1.25, character='warm')
    return out * (0.97 / (np.max(np.abs(out)) + 1e-12))

print("Cargando samples... ", end='', flush=True)

# Kick: largo en downbeat, corto en upbeat. Hats abierta/cerrada. Snare open/ghost.
KICK_DN = _kick_layers(load_sample('kik/dtdk_kick_bong.wav', peak=0.95))
KICK_UP = short_tail(KICK_DN, keep_ms=140)

HAT_O = load_sample('hat/dtdk_hat_napoli.wav', peak=0.85)
HAT_C = short_tail(load_sample('hat/dtdk_hat_press.wav', peak=0.80), keep_ms=55)

SNARE_OPEN   = load_sample('snare/dtdk_snare_rope.wav', peak=0.88)
SNARE_CLOSED = short_tail(load_sample('snare/dtdk_snare_passion.wav', peak=0.88),
                          keep_ms=90)

PERC_LOOP_L, PERC_LOOP_R = load_loop('percus/143bpm.wav', bars=4, peak=0.90)

BAR_S = SPB * STEP_S   # duración de un compás en segundos

def _make_pad_stereo(bars=4):
    # Pad: triadas (110/164/220 Hz) con voces detune repartidas L/R = anchura.
    dur = bars * BAR_S
    n = int(dur * SR)
    t = np.arange(n) / SR
    freqs = (110.0, 164.81, 220.0)
    L = np.zeros(n)
    R = np.zeros(n)
    for f in freqs:
        for i, det in enumerate((-0.003, 0.0, 0.003, -0.0015)):
            wave = np.sin(2 * np.pi * f * (1 + det) * t)
            if i % 2 == 0:
                L += wave * 0.65; R += wave * 0.45
            else:
                L += wave * 0.45; R += wave * 0.65
    for buf in (L, R):
        buf *= 0.85 / (np.max(np.abs(buf)) + 1e-12)
    return L, R

PAD_LOOP_L, PAD_LOOP_R = _make_pad_stereo(4)

print("OK")
print("Sintetizando atmósfera y FX... ", end='', flush=True)

# --- Síntesis de sonidos (numpy, sin samples) -------------------------------
SUB_BOOM = sub_boom(freq=41.0, duration=1.8, decay=1.0, drive=1.4)
RSWELL_1 = reverse_swell(duration=1 * BAR_S, f_center=4000)
RSWELL_BUILD = reverse_swell(duration=4 * BAR_S, f_center=5200)
RSWELL_LONG  = reverse_swell(duration=8 * BAR_S, f_center=4600)   # riser de la pausa
IMPACT_S = impact(duration=2.8, tone_freq=110.0, decay=0.8)

def sub_note(freq=55.0, dur=0.17, decay=0.42, drive=1.35):
    # Sub rodante: seno con env corta + saturación tanh.
    n = int(dur * SR); t = np.arange(n) / SR
    env = np.exp(-t / decay)
    a = int(0.004 * SR)
    if a < n: env[:a] *= np.linspace(0.0, 1.0, a)
    sig = np.sin(2 * np.pi * freq * t) * env
    return np.tanh(sig * drive) / np.tanh(drive)
SUB = sub_note(freq=55.0)

RUMBLE     = rumble_hit(freq=55.0, duration=1.3, decay=0.95, drive=1.3)
RIM_S      = rim(freq=300.0)
SHAKER_S   = shaker(duration=0.05, tilt=0.2)
DRONE_LOOP = atmos_drone(duration=8 * BAR_S, root=55.0, intervals=(0, 7, 12),
                         cutoff=600.0, brightness=0.0)

def synth_stab(freqs=(220.0, 329.63), dur=0.16):
    # Stab corto por FM sobre 2 notas, env rápida + saturación.
    n = int(dur * SR); t = np.arange(n) / SR
    sig = np.zeros(n)
    for f in freqs:
        mod_env = np.exp(-t / 0.015)
        mod = np.sin(2 * np.pi * f * 2 * t) * 2.0 * mod_env
        sig += np.sin(2 * np.pi * f * t + mod)
    sig /= len(freqs)
    env = np.exp(-t / (dur * 0.30))
    a = int(0.002 * SR)
    if a < n: env[:a] *= np.linspace(0, 1, a)
    sig *= env
    sig = np.tanh(sig * 3.0) / np.tanh(3.0)
    return sig * (0.9 / (np.max(np.abs(sig)) + 1e-12))

def synth_ride(dur=0.20):
    # Ride: parciales inarmónicos + ruido, env corta.
    n = int(dur * SR); t = np.arange(n) / SR
    partials = [703, 1103, 1557, 2217, 3175]
    sig = sum(np.sin(2 * np.pi * f * t) * (0.45 / (i + 1)) for i, f in enumerate(partials))
    noise = RND.standard_normal(n) * 0.25
    env = np.exp(-t / 0.055)
    sig = (sig + noise) * env
    return sig * (0.88 / (np.max(np.abs(sig)) + 1e-12))

STAB = synth_stab()
RIDE = synth_ride()
CRASH_S = crash(duration=2.2, bright=1.0)
TOM_S   = tom(freq=150.0)

def synth_clap(dur=0.20):
    # Clap: ráfagas de ruido (4 rebotes) con cuerpo en 1.5k = densidad en el backbeat.
    n = int(dur * SR); t = np.arange(n) / SR
    noise = RND.standard_normal(n)
    noise = eq_mid_boost(noise, freq=1500, gain_db=+4.0, q=1.0)
    env = np.zeros(n)
    for b in (0.0, 0.009, 0.018, 0.028):
        i = int(b * SR)
        if i < n: env[i:] += np.exp(-np.arange(n - i) / (0.011 * SR))
    env /= (np.max(env) + 1e-12)
    sig = noise * (env * 0.8 + np.exp(-t / 0.13) * 0.2)
    sig = eq_low_cut(sig, freq=400)
    return sig * (0.85 / (np.max(np.abs(sig)) + 1e-12))
CLAP = synth_clap()

# HOOK: stabs afinados (Am) = topline recurrente, motivo de 4 notas por compás.
HOOK_FREQS = {'A3': 220.0, 'C4': 261.63, 'E4': 329.63, 'G3': 196.0}
HOOK_NOTE = {nm: synth_stab(freqs=(hz, hz * 1.5), dur=0.24)
             for nm, hz in HOOK_FREQS.items()}
HOOK_MOTIF = [(0, 'A3'), (6, 'C4'), (10, 'E4'), (13, 'G3')]

def synth_acid_note(freq, accent=False):
    # Voz ACID 303 (único elemento melódico): saw+tri+sub → SVF resonante con
    # envolvente de cutoff (el "wow") → VCA. `accent` abre más el filtro y pega más.
    dur = 0.26
    n = int(dur * SR); t = np.arange(n) / SR
    saw = 2.0 * (t * freq % 1.0) - 1.0
    tri = 2.0 * np.abs(2.0 * (t * freq % 1.0) - 1.0) - 1.0
    sub = np.sin(2.0 * np.pi * freq * t)
    det = 0.006
    saw_u1 = 2.0 * ((t * freq * (1 + det)) % 1.0) - 1.0
    saw_u2 = 2.0 * ((t * freq * (1 - det)) % 1.0) - 1.0
    src = (saw * 0.20 + saw_u1 * 0.13 + saw_u2 * 0.13 +
           tri * 0.30 + sub * 0.42)
    cutoff_peak = 1100.0 if accent else 720.0
    f_decay     = 0.13   if accent else 0.09
    cutoff_env  = 150.0 + (cutoff_peak - 150.0) * np.exp(-t / f_decay)
    resonance   = 1.9 if accent else 1.5
    out = np.zeros(n)
    low = band = 0.0
    for i in range(n):
        F    = min(2.0 * np.sin(np.pi * cutoff_env[i] / SR), 0.99)
        low += F * band
        high = src[i] - low - band / resonance
        band += F * high
        out[i] = low
    vca_decay = 0.16 if accent else 0.11
    vca = np.exp(-t / vca_decay) * (1.25 if accent else 1.0)
    a = int(0.005 * SR)
    if a < n: vca[:a] *= np.linspace(0, 1, a)
    out *= vca
    drive = 2.6 if accent else 1.9
    out = np.tanh(out * drive) / np.tanh(drive)
    return out * (0.9 / (np.max(np.abs(out)) + 1e-12))

# Caché de notas acid × (normal, acento) = no re-sintetizar en el bucle.
ACID_FREQS = {'A2': 110.00, 'C3': 130.81, 'D3': 146.83,
              'E3': 164.81, 'G3': 196.00,  'Bb2': 116.54}
print("\nPrecocinando acid notes... ", end='', flush=True)
ACID_NOTE = {(nm, ac): synth_acid_note(hz, accent=ac)
             for nm, hz in ACID_FREQS.items() for ac in (False, True)}
print("OK")
# Único patrón de la pista (la evolución viene del filtro). SPARSE = versión rala.
ACID_PATTERN = [
    (0,  'A2',  True),  (3,  'E3',  False), (5,  'D3',  False),
    (8,  'A2',  True),  (10, 'C3',  False), (13, 'E3',  False),
    (14, 'D3',  False),
    (16, 'A2',  True),  (18, 'Bb2', False), (21, 'A2',  False),
    (24, 'D3',  True),  (26, 'E3',  False), (29, 'A2',  False),
    (31, 'C3',  False),
]

ACID_SPARSE = [
    (0,  'A2', True),  (6,  'E3', False), (8,  'A2', True), (14, 'D3', False),
    (16, 'A2', True),  (22, 'C3', False), (24, 'E3', True), (29, 'A2', False),
]

def synth_vocal_chop(pitch=110.0, dur=1.4):
    # Vocal chop: serie armónica + ruido, formantes vía eq. Textura, no melodía.
    n = int(dur * SR); t = np.arange(n) / SR
    source = sum(np.sin(2 * np.pi * pitch * k * t) * (0.72 ** k) for k in range(1, 14))
    source += RND.standard_normal(n) * 0.10
    att = int(0.06 * SR)
    env = np.zeros(n)
    env[:att] = np.linspace(0, 1, att)
    env[att:] = np.exp(-np.arange(n - att) / (0.45 * SR))
    source *= env
    source = eq_mid_boost(source, freq=570,  gain_db=+9.0, q=5.0)
    source = eq_mid_boost(source, freq=840,  gain_db=+5.0, q=4.0)
    source = eq_mid_boost(source, freq=2500, gain_db=-8.0, q=2.0)
    source = eq_lp(source, freq=2800)
    source = saturate(source, drive=2.5, character='warm')
    return source * (0.8 / (np.max(np.abs(source)) + 1e-12))

VOCAL = synth_vocal_chop(pitch=110.0)

print("OK")

# --- Buffers por capa (L/R) --------------------------------------------------
kick_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
kick_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
snr_L   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
snr_R   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
hat_L   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
hat_R   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
perc_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
perc_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
bass_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
bass_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
fx_L    = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
fx_R    = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
stab_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
stab_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
ride_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
ride_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
pad_L   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
pad_R   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
acid_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
acid_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
vocal_L = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
vocal_R = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
rumble_L = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
rumble_R = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
rim_L   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
rim_R   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
shaker_L = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
shaker_R = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
drone_L = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
drone_R = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
acc_L   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
acc_R   = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
hook_L  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
hook_R  = np.zeros(TOTAL_SAMPLES, dtype=np.float64)

def tile_loop(bufL, bufR, loopL, loopR, start_bar, end_bar, gain=1.0):
    # Repite un loop estéreo desde start_bar hasta end_bar.
    s = spos(start_bar * SPB)
    e = min(spos(end_bar * SPB), TOTAL_SAMPLES)
    nl = len(loopL)
    pos = s
    while pos < e:
        n = min(nl, e - pos)
        bufL[pos:pos + n] += loopL[:n] * gain
        bufR[pos:pos + n] += loopR[:n] * gain
        pos += n

# Capas continuas: percusión, pad y drone se extienden por tramos.
tile_loop(perc_L, perc_R, PERC_LOOP_L, PERC_LOOP_R, 8, 152, gain=1.0)
tile_loop(pad_L,  pad_R,  PAD_LOOP_L,  PAD_LOOP_R,  48, 144, gain=1.0)
tile_loop(drone_L, drone_R, DRONE_LOOP, DRONE_LOOP, 0, 144, gain=1.0)

def place_stereo(bufL, bufR, mono, pos, gain=1.0, pan=0.0):
    # Coloca un sample mono en L/R con paneo (pan -1..+1).
    n = len(mono)
    e = min(pos + n, TOTAL_SAMPLES)
    if e <= pos:
        return
    gl = gain * (1.0 - max(0.0, pan) * 0.5)
    gr = gain * (1.0 - max(0.0, -pan) * 0.5)
    bufL[pos:e] += mono[:e - pos] * gl
    bufR[pos:e] += mono[:e - pos] * gr

def place_at_bar(bufL, bufR, mono, bar, gain=1.0, pan=0.0):
    place_stereo(bufL, bufR, mono, spos(bar * SPB), gain, pan)

def place_end_at_bar(bufL, bufR, mono, end_bar, gain=1.0):
    # Coloca un sample que TERMINA al inicio de end_bar (swells/risers a un drop).
    e = spos(end_bar * SPB)
    n = len(mono)
    s = max(0, e - n)
    seg = mono[-(e - s):]
    bufL[s:e] += seg * gain
    bufR[s:e] += seg * gain * 0.97

# --- FX de transición (impacto, swells, crashes, riser de la pausa) ---------
place_at_bar(fx_L, fx_R, IMPACT_S, 0, 0.30)
# Intro: wash con los hats (4) y transiciones del respiro sin bombo (16/24) y groove-in (32).
place_end_at_bar(fx_L, fx_R, RSWELL_1, 4,  0.10)
place_end_at_bar(fx_L, fx_R, RSWELL_1, 16, 0.11)
place_end_at_bar(fx_L, fx_R, RSWELL_1, 24, 0.12)
place_end_at_bar(fx_L, fx_R, RSWELL_1, 32, 0.13)
place_at_bar(fx_L, fx_R, SUB_BOOM, 32, 0.14)
place_at_bar(fx_L, fx_R, SUB_BOOM, 112, 0.22)
place_end_at_bar(fx_L, fx_R, RSWELL_1, 112, 0.15)

# Pausa (80-95): swell al vacío (80) y al drop (96) + boom cuando vuelve el suelo.
place_end_at_bar(fx_L, fx_R, RSWELL_1, 80,  0.16)
place_end_at_bar(fx_L, fx_R, RSWELL_1, 96,  0.20)
place_at_bar(fx_L, fx_R, SUB_BOOM, 96, 0.18)

# Crashes en aperturas de sección + tom-fill anunciando el peak (111).
for _cbar, _cg in ((8, 0.30), (24, 0.44), (48, 0.50), (80, 0.42), (96, 0.45),
                   (112, 0.60), (144, 0.40)):
    place_at_bar(acc_L, acc_R, CRASH_S, _cbar, _cg)
place_at_bar(fx_L, fx_R, SUB_BOOM, 24, 0.16)
for _i, _st in enumerate((8, 10, 12, 14)):
    _p = spos(111 * SPB + _st)
    place_stereo(acc_L, acc_R, TOM_S, _p, gain=0.40 + 0.06 * _i,
                 pan=(0.5 if _i % 2 == 0 else -0.5))

# Breakdown atmosférico hacia el drop (96): riser de reverb inversa largo (88→96),
# sin redoble de snare. La tensión la construyen filtro del acid + pad/drone.
place_end_at_bar(fx_L, fx_R, RSWELL_LONG,  96, 0.26)
place_end_at_bar(fx_L, fx_R, RSWELL_BUILD, 96, 0.14)

print(f"Secuenciando {BARS} barras... ", end='', flush=True)

# --- Mapa de secciones -------------------------------------------------------
def in_intro(bar):    return bar < 32
def in_groovein(bar): return 32 <= bar < 48
def in_main(bar):     return 48 <= bar < 80
def in_break(bar):    return 80 <= bar < 96
def in_rebuild(bar):  return 96 <= bar < 112
def in_peak(bar):     return 112 <= bar < 144
def in_outro(bar):    return bar >= 144

def in_groove(bar):
    return (in_groovein(bar) or in_main(bar) or in_rebuild(bar) or in_peak(bar))

STOP_KICK_BARS = tuple(range(79, 96))        # kick fuera toda la pausa
KICK_DROP_BARS = (55, 111, 135, 143)         # succión 1 compás en fin de frase
ACID_SKIP_BARS = (46, 78, 110)               # acid calla antes de cambio de sección
NO_KICK_BARS = frozenset(range(16, 24))      # respiro: bombo/snare/stab/ride/hook fuera

# --- Secuenciación: escribe cada compás en los buffers ----------------------
for bar in range(BARS):
    gs      = bar * SPB
    IS_FILL = (bar % 8 == 7)
    PHRASE     = bar // 8
    PHRASE_ALT = (PHRASE % 2 == 1)       # alterna sonidos cada 8 compases
    BREATHER   = bar in NO_KICK_BARS

    # KICK 4x4 + RUMBLE (fade-in los 2 primeros compases).
    kgain = min(1.0, 0.80 + 0.10 * bar) if bar < 2 else 1.0
    if (bar not in STOP_KICK_BARS and bar not in KICK_DROP_BARS
            and bar not in NO_KICK_BARS):
        for s in (0, 4, 8, 12):
            smp = KICK_DN if s in (0, 8) else KICK_UP
            place(kick_L, smp, spos(gs + s), kgain)
            place(kick_R, smp, spos(gs + s), kgain)
        for s in (0, 4, 8, 12):
            place(rumble_L, RUMBLE, spos(gs + s), 0.85)
            place(rumble_R, RUMBLE, spos(gs + s), 0.85)

    # SUB rodante en los off-beats; la ganancia depende de la sección.
    sub_gain = 0.0
    if in_intro(bar) and bar >= 8:
        sub_gain = min(0.85, 0.35 + 0.05 * (bar - 8))
    elif in_groovein(bar) or in_main(bar):
        sub_gain = 0.92
    elif in_break(bar):
        sub_gain = min(0.58, 0.45 + 0.012 * (bar - 80))   # rueda toda la pausa
    elif in_rebuild(bar):
        sub_gain = min(0.98, 0.85 + 0.016 * (bar - 96))
    elif in_peak(bar):
        sub_gain = 1.0
    elif in_outro(bar) and bar < 157:
        sub_gain = 0.85 * (1.0 - (bar - 144) / 13.0)
    if sub_gain > 0.01:
        for st in (2, 3, 6, 7, 10, 11, 14, 15):
            acc = st in (2, 6, 10, 14)
            v = (0.95 if acc else 0.60) * sub_gain
            p = spos(gs + st)
            place(bass_L, SUB, p, v)
            place(bass_R, SUB, p, v)
        # Respiro sin bombo: sub también en los downbeats = ancla la pulsación.
        if BREATHER:
            for st in (0, 8):
                p = spos(gs + st)
                place(bass_L, SUB, p, 0.80 * sub_gain)
                place(bass_R, SUB, p, 0.80 * sub_gain)

    # HI-HATS: cerradas en las 16 (drops aleatorios + humanize), abiertas en off-beats.
    if bar >= 4:
        for st in range(16):
            if st % 4 != 0 and RND.random() < 0.08:
                continue
            acc = st in (2, 6, 10, 14)
            vc = humanize_vel(0.32 if acc else 0.19, 0.05, RND)
            pc = humanize_pos(spos_sw(gs + st), 2.0, RND)
            place(hat_L, HAT_C, pc, vc * 0.85)
            place(hat_R, HAT_C, pc, vc * 0.70)
        if not in_break(bar):
            for st in (2, 6, 10, 14):
                po = humanize_pos(spos_sw(gs + st), 2.0, RND)
                vo = humanize_vel(0.55, 0.08, RND)
                place(hat_L, HAT_O, po, vo * 0.60)
                place(hat_R, HAT_O, po, vo * 0.95)
            if PHRASE_ALT:   # hat abierto extra al final de la frase impar
                pl = humanize_pos(spos_sw(gs + 15), 2.0, RND)
                vl = humanize_vel(0.50, 0.06, RND)
                place(hat_L, HAT_O, pl, vl * 0.60)
                place(hat_R, HAT_O, pl, vl * 0.95)

    # SNARE: backbeat (4,12) + clap, ghost notes y fill de fin de frase.
    if in_groove(bar) and not BREATHER:
        for st in (4, 12):
            pb = humanize_pos(spos(gs + st), 1.5, RND)
            place(snr_L, SNARE_OPEN, pb, humanize_vel(0.60, 0.06, RND) * 0.97)
            place(snr_R, SNARE_OPEN, pb, humanize_vel(0.60, 0.06, RND))
            if in_groovein(bar):
                place(snr_L, CLAP, pb, humanize_vel(0.22, 0.04, RND) * 0.9)
                place(snr_R, CLAP, pb, humanize_vel(0.22, 0.04, RND))
            elif in_main(bar) or in_peak(bar):
                place(snr_L, CLAP, pb, humanize_vel(0.34, 0.05, RND) * 0.9)
                place(snr_R, CLAP, pb, humanize_vel(0.34, 0.05, RND))
        for st in (6, 10, 14, 15):
            if RND.random() < 0.38:
                pg = humanize_pos(spos_sw(gs + st), 3.0, RND)
                vg = humanize_vel(0.18, 0.05, RND)
                place(snr_L, SNARE_CLOSED, pg, vg * 0.9)
                place(snr_R, SNARE_CLOSED, pg, vg)
        if IS_FILL:
            for st in (13, 14, 15):
                pf = humanize_pos(spos_sw(gs + st), 2.0, RND)
                vf = humanize_vel(0.30 + 0.07 * (st - 13), 0.04, RND)
                place(snr_L, SNARE_CLOSED, pf, vf * 0.95)
                place(snr_R, SNARE_CLOSED, pf, vf)

    # RIM cada 3 steps (polirritmia) paneado L/R + SHAKER en las semicorcheas.
    if in_groove(bar):
        for st in range(16):
            if (gs + st) % 3 == 0:
                pr  = humanize_pos(spos_sw(gs + st), 2.0, RND)
                pan = 0.5 if ((gs + st) // 3) % 2 == 0 else -0.5
                place_stereo(rim_L, rim_R, RIM_S, pr,
                             gain=humanize_vel(0.50, 0.06, RND), pan=pan)
        for st in range(16):
            if st % 2 == 1 and RND.random() < 0.22:
                continue
            ps  = humanize_pos(spos_sw(gs + st), 2.5, RND)
            vsh = humanize_vel(0.30 if st % 2 == 0 else 0.20, 0.05, RND)
            pan = 0.4 if st % 2 == 0 else -0.4
            place_stereo(shaker_L, shaker_R, SHAKER_S, ps, gain=vsh, pan=pan)

    # STAB: main/rebuild/peak (fuera del groove-in para no apilar con el hook).
    if (in_main(bar) or in_rebuild(bar) or in_peak(bar)) and not BREATHER:
        if in_peak(bar):
            stab_steps, stab_gain = (2, 6, 10, 14), 0.85
        elif in_rebuild(bar):
            stab_steps, stab_gain = (2,), 0.60
        else:
            stab_steps = (6, 14) if PHRASE_ALT else (2, 10)
            stab_gain = 0.70
        for st in stab_steps:
            place_stereo(stab_L, stab_R, STAB, spos(gs + st), gain=stab_gain)

    # HOOK: motivo cada 4 barras solo en groove-in y peak (en main manda el acid).
    if (in_groovein(bar) or in_peak(bar)) and bar % 4 == 0 and not BREATHER:
        hg = 0.85 if in_peak(bar) else 0.50
        for st, note in HOOK_MOTIF:
            place_stereo(hook_L, hook_R, HOOK_NOTE[note], spos_sw(gs + st),
                         gain=hg, pan=(0.25 if st % 4 == 0 else -0.25))

    # ACID (melodía): patrón fijo; varía la ganancia y denso/ralo. Compases pares.
    if bar % 2 == 0 and bar not in ACID_SKIP_BARS:
        ag = pat = None
        if in_intro(bar) and bar >= 8:
            ag = 0.32 if bar < 16 else (0.52 if bar < 24 else 0.58)
            pat = ACID_SPARSE
        elif in_groovein(bar):
            ag = 0.62
            pat = ACID_SPARSE if PHRASE_ALT else ACID_PATTERN
        elif in_main(bar):
            ag, pat = 0.82, ACID_PATTERN
        elif in_break(bar):
            ag, pat = 0.50, ACID_SPARSE
        elif in_rebuild(bar):
            ag, pat = 0.85, ACID_PATTERN
        elif in_peak(bar):
            ag, pat = 0.94, ACID_PATTERN
        if pat is not None:
            thin = (bar % 16 == 14)   # adelgaza cada 16 barras
            for st, note, acc in pat:
                if thin and not acc and (st % 3 == 0):
                    continue
                p = spos_sw(gs + st)
                place(acid_L, ACID_NOTE[(note, acc)], p, ag)
                place(acid_R, ACID_NOTE[(note, acc)], p, ag)

    # ACID THROW: nota acentuada en el step 14 de cada barra-fill (la lanza el delay).
    if IS_FILL and (in_main(bar) or in_rebuild(bar) or in_peak(bar)):
        pt = spos_sw(gs + 14)
        place(acid_L, ACID_NOTE[('A2', True)], pt, 0.95)
        place(acid_R, ACID_NOTE[('A2', True)], pt, 0.95)

    # RIDE: solo rebuild y peak (descarga los agudos donde ya hay hats/shaker/rim).
    if (in_rebuild(bar) or in_peak(bar)) and not BREATHER:
        if in_peak(bar):
            for st in range(16):
                place_stereo(ride_L, ride_R, RIDE, spos(gs + st),
                             gain=0.70 if st % 2 == 0 else 0.45)
        else:
            rg = 0.60
            ride_steps = (2, 6, 10, 14) if PHRASE_ALT else (0, 4, 8, 12)
            for st in ride_steps:
                place_stereo(ride_L, ride_R, RIDE, spos(gs + st), gain=rg)

    # INTRO: rim + shaker aparecen en 16-31 (la percusión toma el mando sin bombo).
    if in_intro(bar) and bar >= 16:
        for st in range(16):
            if (gs + st) % 3 == 0:
                pr  = humanize_pos(spos_sw(gs + st), 2.0, RND)
                pan = 0.5 if ((gs + st) // 3) % 2 == 0 else -0.5
                place_stereo(rim_L, rim_R, RIM_S, pr,
                             gain=humanize_vel(0.42, 0.06, RND), pan=pan)
        for st in range(16):
            if st % 2 == 1 and RND.random() < 0.25:
                continue
            ps  = humanize_pos(spos_sw(gs + st), 2.5, RND)
            vsh = humanize_vel(0.28 if st % 2 == 0 else 0.18, 0.05, RND)
            pan = 0.4 if st % 2 == 0 else -0.4
            place_stereo(shaker_L, shaker_R, SHAKER_S, ps, gain=vsh, pan=pan)
    # Crescendo de snare en el último compás del intro (31) → empuja al 32.
    if bar == 31:
        for _j, st in enumerate((8, 10, 12, 13, 14, 15)):
            pf = humanize_pos(spos_sw(gs + st), 2.0, RND)
            vf = humanize_vel(0.18 + 0.06 * _j, 0.04, RND)
            place(snr_L, SNARE_CLOSED, pf, vf * 0.95)
            place(snr_R, SNARE_CLOSED, pf, vf)

# VOCAL chop: hits al inicio de secciones clave + entrada de la pausa.
_VOCAL_HITS = {
    32: 0.18, 48: 0.22, 64: 0.20,
    80: 0.30, 82: 0.26, 84: 0.22,
    96: 0.28, 112: 0.28, 128: 0.24, 136: 0.20,
}
for _vbar, _vg in _VOCAL_HITS.items():
    place_stereo(vocal_L, vocal_R, VOCAL, spos(_vbar * SPB), gain=_vg)

print("OK")
print("Procesando buses... ", end='', flush=True)

# --- Envolventes de energía por capa ----------------------------------------
# breakpoint_env: curva de ganancia (0..1) por (compás, valor). Multiplica el
# buffer = automatiza el fade-in/out de la capa según la sección.
HAT_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.4), (16, 0.7), (32, 0.9), (48, 1.0),
    (63, 1.0), (64, 0.0), (71, 0.0), (72, 1.0),       # hats fuera 64-71 (groove desnudo)
    (79, 1.0), (80, 0.25), (95, 0.40), (96, 1.0),     # pausa: adelgazan, vuelven en el drop
    (112, 1.0), (144, 0.85), (151, 0.80), (152, 0.0), # outro: fuera en 152
], bpm=BPM)

PERC_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (8, 0.0), (12, 0.42), (16, 0.65), (48, 0.92),   # entra en 8, manda 16-23
    (55, 0.92), (56, 0.0), (63, 0.0), (64, 0.92),             # perc fuera 56-63
    (79, 0.92), (80, 0.25), (88, 0.12), (95, 0.30), (96, 0.95),  # pausa + drop
    (112, 1.0), (144, 0.50), (159, 0.0),
], bpm=BPM)

STAB_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (32, 0.55), (48, 0.80),
    (79, 0.80), (80, 0.0), (96, 0.70), (112, 1.0), (144, 0.0),
], bpm=BPM)

RIDE_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (32, 0.45), (48, 0.75),
    (79, 0.75), (80, 0.0),
    (96, 0.80), (112, 1.0), (144, 0.0),
], bpm=BPM)

HOOK_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (31, 0.0), (32, 0.55), (48, 0.85),
    (79, 0.85), (80, 0.0),
    (111, 0.0), (112, 1.0), (143, 1.0), (144, 0.0),
], bpm=BPM)

PAD_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (46, 0.0), (48, 0.60),
    (79, 0.60), (80, 1.0), (95, 1.0), (96, 0.60),     # pad llena la pausa
    (112, 0.45), (144, 0.0),
], bpm=BPM)

ACID_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (16, 0.30), (24, 0.48), (32, 0.66), (48, 0.88),
    (80, 0.62), (88, 0.78), (96, 0.88),               # acid crece en la pausa
    (112, 1.0), (144, 0.45), (151, 0.40), (152, 0.0), # outro: fuera en 152
], bpm=BPM)

# Cutoff del filtro del ACID = su forma de evolucionar (abre intro→peak, cierra en pausa).
ACID_CUT = breakpoint_env(TOTAL_SAMPLES, [
    (0, 650), (16, 950), (24, 1150), (32, 1350),
    (48, 1500), (56, 1800), (64, 1350), (72, 1900), (79, 2050),
    (80, 500), (84, 900), (88, 1500), (92, 2200), (95, 3000), (96, 1000),  # riser en la pausa
    (104, 1500), (112, 3600), (140, 4400), (144, 1100), (159, 500),
], bpm=BPM)
ACID_WOB = lfo(TOTAL_SAMPLES, rate_bars=4.0, depth=480, center=0.0,
               shape='tri', bpm=BPM)   # wobble del cutoff
ACID_CUTOFF = np.clip(ACID_CUT + ACID_WOB, 360, 5000)

VOCAL_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (48, 0.70), (80, 0.85), (112, 0.88), (144, 0.0),
], bpm=BPM)

RUMBLE_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (20, 0.0), (32, 0.55), (48, 0.85), (80, 0.80), (96, 0.85),
    (112, 1.0), (144, 0.50), (157, 0.0),
], bpm=BPM)

RIM_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (16, 0.50), (32, 0.70), (48, 0.90),
    (79, 0.90), (80, 0.20), (95, 0.20), (96, 0.90),
    (112, 1.0), (144, 0.0),
], bpm=BPM)

SHAKER_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (16, 0.42), (32, 0.60), (48, 0.85),
    (79, 0.85), (80, 0.30), (95, 0.25), (96, 0.90),
    (112, 1.0), (144, 0.0),
], bpm=BPM)

DRONE_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.30), (4, 0.45), (16, 0.50), (40, 0.50), (46, 0.45), (48, 0.60),
    (78, 0.60), (80, 0.95), (95, 1.0), (96, 0.60),    # drone llena la pausa
    (112, 0.60), (144, 0.0),
], bpm=BPM)

SHAKER_CUT = np.clip(lfo(TOTAL_SAMPLES, rate_bars=8.0, depth=3000, center=9500,
                         shape='sin', bpm=BPM), 5500, 13000)

# --- Procesado por bus -------------------------------------------------------
# Cada capa: low-cut + EQ + saturación + comp + reverb/delay. El sidechain al
# kick_trigger hace respirar las capas al ritmo del bombo.

# KICK
for ch in [kick_L, kick_R]:
    ch[:] = eq_low_cut(ch, freq=42)
    ch[:] = eq_low_shelf(ch, freq=55,   gain_db=+1.0)
    ch[:] = eq_mid_boost(ch, freq=110,  gain_db=+1.5, q=1.2)
    ch[:] = eq_mid_boost(ch, freq=200,  gain_db=-2.0, q=1.4)
    ch[:] = eq_mid_boost(ch, freq=380,  gain_db=-3.5, q=1.0)
    ch[:] = eq_mid_boost(ch, freq=700,  gain_db=-2.0, q=1.5)
    ch[:] = eq_mid_boost(ch, freq=3400, gain_db=+3.0, q=1.6)
    ch[:] = eq_lp(ch, freq=5500)
    ch[:] = saturate(ch, drive=1.3, character='warm')
    ch[:] = compress(ch, threshold=0.38, ratio=3.5, attack_ms=1.5, release_ms=80)

kick_trigger = (kick_L + kick_R) * 0.5   # disparador del sidechain

# Eco ping-pong del kick (dotted 1/8) filtrado y duckeado por el propio kick.
KICK_DLY_S = (60.0 / BPM) * 0.75
def _kick_echo_pp(mono):
    tap = eq_low_cut(mono, freq=170)
    d   = int(KICK_DLY_S * SR)
    wetL = np.zeros_like(mono)
    wetR = np.zeros_like(mono)
    fb, n_ech = 0.44, 5
    for k in range(1, n_ech + 1):
        sh = k * d
        if sh >= len(mono):
            break
        g = fb ** k
        seg = tap[:len(mono) - sh] * g
        if k % 2 == 1:
            wetL[sh:] += seg
            wetR[sh:] += seg * 0.35
        else:
            wetR[sh:] += seg
            wetL[sh:] += seg * 0.35
    duck = lambda w: sidechain_compress(w, kick_trigger, threshold=0.20, ratio=6.0,
                                        attack_ms=1.0, release_ms=60.0)
    return duck(wetL), duck(wetR)
KDLY_WET = 0.18
_ke_l, _ke_r = _kick_echo_pp(kick_trigger)
kick_L[:] = kick_L + _ke_l * KDLY_WET
kick_R[:] = kick_R + _ke_r * KDLY_WET

# HATS: dueños del brillo (8-10k); hueco en 1.2k y carve en 5k (para snare/perc).
for ch in [hat_L, hat_R]:
    ch[:] = eq_high_shelf_biquad(ch, freq=9500, gain_db=+2.0)
    ch[:] = eq_mid_boost(ch,      freq=1200, gain_db=-2.5, q=1.2)
    ch[:] = eq_mid_boost(ch,      freq=5000, gain_db=-1.5, q=1.5)
    ch[:] = compress(ch, threshold=0.55, ratio=2.5, attack_ms=2.5, release_ms=55)
hat_L[:] *= HAT_ENERGY
hat_R[:] *= HAT_ENERGY

# PERC loop: EQ + saturación + comp + sidechain, delay ping-pong y reverb corta.
for ch in [perc_L, perc_R]:
    ch[:] = eq_low_cut(ch, freq=160)
    ch[:] = eq_mid_boost(ch, freq=400,  gain_db=-2.0, q=1.0)
    ch[:] = eq_mid_boost(ch, freq=2600, gain_db=+1.0, q=1.0)
    ch[:] = eq_mid_boost(ch, freq=4500, gain_db=+2.0, q=1.4)
    ch[:] = eq_lp(ch, freq=14000)
    ch[:] = eq_high_shelf_biquad(ch, freq=8000, gain_db=-1.5)
    ch[:] = saturate(ch, drive=1.2, character='warm')
    ch[:] = compress(ch, threshold=0.45, ratio=3.0, attack_ms=2.0, release_ms=70)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.28, ratio=4.0,
                                attack_ms=1.5, release_ms=70.0)
PERC_DELAY_S = (60.0 / BPM) * 0.75
pdl, pdr = delay_pingpong(perc_L, perc_R, PERC_DELAY_S, feedback=0.32, n_echoes=4, wet=1.0)
pdl = sidechain_compress(pdl - perc_L, kick_trigger, threshold=0.22, ratio=5.0,
                         attack_ms=1.0, release_ms=60.0)
pdr = sidechain_compress(pdr - perc_R, kick_trigger, threshold=0.22, ratio=5.0,
                         attack_ms=1.0, release_ms=60.0)
pdl[:] = eq_lp(pdl, freq=5500)
pdr[:] = eq_lp(pdr, freq=5500)
perc_L[:] = perc_L + pdl * 0.06
perc_R[:] = perc_R + pdr * 0.06
perc_L[:] = reverb_space(perc_L, predelay_ms=14, decay=0.30, room=0.36,
                         damping=0.70, wet=0.10)
perc_R[:] = reverb_space(perc_R, predelay_ms=19, decay=0.30, room=0.38,
                         damping=0.70, wet=0.11)
perc_L[:] *= PERC_ENERGY
perc_R[:] *= PERC_ENERGY

# SNARE: cuerpo 220, crack 3.2k, aire 6.5k.
for ch in [snr_L, snr_R]:
    ch[:] = eq_low_cut(ch, freq=180)
    ch[:] = eq_mid_boost(ch, freq=220,  gain_db=+2.0, q=1.2)
    ch[:] = eq_mid_boost(ch, freq=3200, gain_db=+2.5, q=1.4)
    ch[:] = eq_high_shelf_biquad(ch, freq=6500, gain_db=+2.0)
    ch[:] = compress(ch, threshold=0.40, ratio=4.0, attack_ms=1.0, release_ms=50)

# SUB: LP 175 + sidechain duro al kick = graves limpios.
for ch in [bass_L, bass_R]:
    ch[:] = eq_low_cut(ch, freq=33)
    ch[:] = eq_low_shelf(ch, freq=60, gain_db=+1.5)
    ch[:] = eq_lp(ch, freq=175)
    ch[:] = compress(ch, threshold=0.34, ratio=4.0, attack_ms=6.0, release_ms=90, makeup_db=1.0)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.16, ratio=12.0,
                                attack_ms=0.5, release_ms=105.0)

# FX (boom/swell): reverb plate generosa.
for ch in [fx_L, fx_R]:
    ch[:] = eq_low_shelf(ch, freq=60, gain_db=+1.5)
    ch[:] = compress(ch, threshold=0.55, ratio=2.5, attack_ms=3, release_ms=140)
fx_L[:] = reverb_plate(fx_L, decay=0.45, room=0.55, wet=0.22)
fx_R[:] = reverb_plate(fx_R, decay=0.45, room=0.58, wet=0.26)

# STAB: saturado, comp, sidechain, reverb corta.
for ch in [stab_L, stab_R]:
    ch[:] = eq_low_cut(ch, freq=200)
    ch[:] = eq_mid_boost(ch, freq=400,  gain_db=-2.0, q=1.0)
    ch[:] = saturate(ch, drive=1.4, character='warm')
    ch[:] = compress(ch, threshold=0.35, ratio=5.0, attack_ms=1.0, release_ms=60)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.25, ratio=5.0,
                                attack_ms=1.0, release_ms=50.0)
stab_L[:] = reverb_space(stab_L, predelay_ms=8,  decay=0.22, room=0.28, damping=0.75, wet=0.12)
stab_R[:] = reverb_space(stab_R, predelay_ms=12, decay=0.22, room=0.30, damping=0.75, wet=0.12)
stab_L[:] *= STAB_ENERGY
stab_R[:] *= STAB_ENERGY

# RIDE: agudos (low-cut 2k) + brillo moderado.
for ch in [ride_L, ride_R]:
    ch[:] = eq_low_cut(ch, freq=2000)
    ch[:] = eq_high_shelf_biquad(ch, freq=8000, gain_db=+1.5)
    ch[:] = compress(ch, threshold=0.50, ratio=2.5, attack_ms=3.0, release_ms=60)
ride_L[:] *= RIDE_ENERGY
ride_R[:] *= RIDE_ENERGY

# PAD: oscuro (LP 1.2k) + reverb larga = colchón armónico.
for ch in [pad_L, pad_R]:
    ch[:] = eq_low_cut(ch, freq=60)
    ch[:] = eq_lp(ch, freq=1200)
    ch[:] = compress(ch, threshold=0.55, ratio=2.0, attack_ms=30, release_ms=200)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.30, ratio=3.0,
                                attack_ms=2.0, release_ms=120.0)
pad_L[:] = reverb_plate(pad_L, decay=0.55, room=0.65, wet=0.40)
pad_R[:] = reverb_plate(pad_R, decay=0.55, room=0.68, wet=0.44)
pad_L[:] *= PAD_ENERGY
pad_R[:] *= PAD_ENERGY

# ACID: moving_lowpass(ACID_CUTOFF) → el patrón fijo evoluciona por filtro.
for ch in [acid_L, acid_R]:
    ch[:] = eq_low_cut(ch, freq=50)
    ch[:] = eq_low_shelf(ch, freq=90, gain_db=+2.5)
    ch[:] = eq_mid_boost(ch, freq=700, gain_db=-2.0, q=1.2)
    ch[:] = compress(ch, threshold=0.32, ratio=6.0, attack_ms=2.0, release_ms=80)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.18, ratio=8.0,
                                attack_ms=0.5, release_ms=90.0)
acid_L[:] = moving_lowpass(acid_L, ACID_CUTOFF, q=0.75)
acid_R[:] = moving_lowpass(acid_R, ACID_CUTOFF, q=0.75)
acid_L[:] = saturate(acid_L, drive=1.15, character='warm')
acid_R[:] = saturate(acid_R, drive=1.15, character='warm')
ad_l, ad_r = delay_pingpong(acid_L, acid_R, (60.0 / BPM) * 0.75,
                            feedback=0.30, n_echoes=4, wet=1.0)
ad_l = sidechain_compress(ad_l - acid_L, kick_trigger, threshold=0.20, ratio=6.0,
                          attack_ms=1.0, release_ms=60.0)
ad_r = sidechain_compress(ad_r - acid_R, kick_trigger, threshold=0.20, ratio=6.0,
                          attack_ms=1.0, release_ms=60.0)
acid_L[:] = acid_L + eq_lp(ad_l, freq=4000) * 0.10
acid_R[:] = acid_R + eq_lp(ad_r, freq=4000) * 0.10
acid_L[:] = reverb_space(acid_L, predelay_ms=6, decay=0.16, room=0.20, damping=0.85, wet=0.07)
acid_R[:] = reverb_space(acid_R, predelay_ms=8, decay=0.16, room=0.22, damping=0.85, wet=0.07)
acid_L[:] *= ACID_ENERGY
acid_R[:] *= ACID_ENERGY

# VOCAL: reverb muy húmeda = lejano, fantasmal.
for ch in [vocal_L, vocal_R]:
    ch[:] = eq_low_cut(ch, freq=80)
    ch[:] = eq_mid_boost(ch, freq=250, gain_db=-3.0, q=1.2)
    ch[:] = compress(ch, threshold=0.40, ratio=4.0, attack_ms=8.0, release_ms=150)
vocal_L[:] = reverb_plate(vocal_L, decay=0.72, room=0.78, wet=0.55)
vocal_R[:] = reverb_plate(vocal_R, decay=0.72, room=0.82, wet=0.60)
vocal_L[:] *= VOCAL_ENERGY
vocal_R[:] *= VOCAL_ENERGY

# RUMBLE: reverb grave + LP estricto + sidechain fuerte = cola sub bajo el kick.
for ch in [rumble_L, rumble_R]:
    ch[:] = eq_low_cut(ch, freq=30)
    ch[:] = eq_lp(ch, freq=130)
    ch[:] = compress(ch, threshold=0.40, ratio=3.0, attack_ms=8, release_ms=120)
rumble_L[:] = reverb_space(rumble_L, predelay_ms=10, decay=0.55, room=0.50, damping=0.60, wet=0.50)
rumble_R[:] = reverb_space(rumble_R, predelay_ms=14, decay=0.55, room=0.52, damping=0.60, wet=0.50)
rumble_L[:] = eq_lp(rumble_L, freq=150)
rumble_R[:] = eq_lp(rumble_R, freq=150)
rumble_L[:] = sidechain_compress(rumble_L, kick_trigger, threshold=0.15, ratio=10.0,
                                 attack_ms=1.0, release_ms=130.0)
rumble_R[:] = sidechain_compress(rumble_R, kick_trigger, threshold=0.15, ratio=10.0,
                                 attack_ms=1.0, release_ms=130.0)
rumble_L[:] *= RUMBLE_ENERGY
rumble_R[:] *= RUMBLE_ENERGY

# RIM: cuerpo (1-3k), agudo recortado (fuera de los hats), delay ping-pong duckeado.
for ch in [rim_L, rim_R]:
    ch[:] = eq_low_cut(ch, freq=250)
    ch[:] = eq_mid_boost(ch, freq=1800, gain_db=+2.0, q=1.0)
    ch[:] = eq_high_shelf_biquad(ch, freq=8500, gain_db=-2.5)
    ch[:] = compress(ch, threshold=0.45, ratio=3.0, attack_ms=1.0, release_ms=50)
RIM_DELAY_S = (60.0 / BPM) * 0.5
rml, rmr = delay_pingpong(rim_L, rim_R, RIM_DELAY_S, feedback=0.34, n_echoes=5, wet=1.0)
rml = sidechain_compress(rml - rim_L, kick_trigger, threshold=0.22, ratio=5.0,
                         attack_ms=1.0, release_ms=60.0)
rmr = sidechain_compress(rmr - rim_R, kick_trigger, threshold=0.22, ratio=5.0,
                         attack_ms=1.0, release_ms=60.0)
rim_L[:] = rim_L + eq_lp(rml, freq=6000) * 0.18
rim_R[:] = rim_R + eq_lp(rmr, freq=6000) * 0.18
rim_L[:] = reverb_space(rim_L, predelay_ms=10, decay=0.20, room=0.25, damping=0.70, wet=0.10)
rim_R[:] = reverb_space(rim_R, predelay_ms=13, decay=0.20, room=0.27, damping=0.70, wet=0.10)
rim_L[:] *= RIM_ENERGY
rim_R[:] *= RIM_ENERGY

# SHAKER: aire (>10k), filtro móvil que respira, sidechain.
for ch in [shaker_L, shaker_R]:
    ch[:] = eq_low_cut(ch, freq=3500)
    ch[:] = compress(ch, threshold=0.50, ratio=2.5, attack_ms=1.0, release_ms=40)
shaker_L[:] = moving_lowpass(shaker_L, SHAKER_CUT, q=0.70)
shaker_R[:] = moving_lowpass(shaker_R, SHAKER_CUT, q=0.70)
shaker_L[:] = sidechain_compress(shaker_L, kick_trigger, threshold=0.30, ratio=3.0,
                                 attack_ms=1.0, release_ms=50.0)
shaker_R[:] = sidechain_compress(shaker_R, kick_trigger, threshold=0.30, ratio=3.0,
                                 attack_ms=1.0, release_ms=50.0)
shaker_L[:] *= SHAKER_ENERGY
shaker_R[:] *= SHAKER_ENERGY

# DRONE: muy oscuro (LP 600) + reverb = zumbido de fondo.
for ch in [drone_L, drone_R]:
    ch[:] = eq_low_cut(ch, freq=70)
    ch[:] = eq_lp(ch, freq=600)
    ch[:] = compress(ch, threshold=0.50, ratio=2.0, attack_ms=30, release_ms=200)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.25, ratio=4.0,
                                attack_ms=2.0, release_ms=140.0)
drone_L[:] = reverb_plate(drone_L, decay=0.60, room=0.60, wet=0.35)
drone_R[:] = reverb_plate(drone_R, decay=0.60, room=0.63, wet=0.40)
drone_L[:] *= DRONE_ENERGY
drone_R[:] *= DRONE_ENERGY

# ACENTOS (crash/tom): low-cut, brillo, reverb media.
for ch in [acc_L, acc_R]:
    ch[:] = eq_low_cut(ch, freq=120)
    ch[:] = eq_high_shelf_biquad(ch, freq=9000, gain_db=+2.0)
    ch[:] = compress(ch, threshold=0.50, ratio=2.5, attack_ms=3.0, release_ms=120)
acc_L[:] = reverb_plate(acc_L, decay=0.45, room=0.55, wet=0.22)
acc_R[:] = reverb_plate(acc_R, decay=0.45, room=0.58, wet=0.26)

# HOOK: presencia media, saturado, sidechain + delay/reverb.
for ch in [hook_L, hook_R]:
    ch[:] = eq_low_cut(ch, freq=180)
    ch[:] = eq_mid_boost(ch, freq=1200, gain_db=+2.0, q=1.0)
    ch[:] = saturate(ch, drive=1.5, character='warm')
    ch[:] = compress(ch, threshold=0.38, ratio=4.0, attack_ms=2.0, release_ms=70)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.22, ratio=5.0,
                                attack_ms=1.0, release_ms=70.0)
hd_l, hd_r = delay_pingpong(hook_L, hook_R, (60.0 / BPM) * 0.75,
                            feedback=0.28, n_echoes=4, wet=1.0)
hook_L[:] = hook_L + eq_lp(hd_l - hook_L, freq=4500) * 0.12
hook_R[:] = hook_R + eq_lp(hd_r - hook_R, freq=4500) * 0.12
hook_L[:] = reverb_space(hook_L, predelay_ms=10, decay=0.28, room=0.34, damping=0.70, wet=0.14)
hook_R[:] = reverb_space(hook_R, predelay_ms=13, decay=0.28, room=0.36, damping=0.70, wet=0.15)
hook_L[:] *= HOOK_ENERGY
hook_R[:] *= HOOK_ENERGY

# --- Reverb SEND compartida (sala común para cohesión) ----------------------
send_L = (perc_L * 0.45 + stab_L * 0.65 + rim_L * 0.40 + snr_L * 0.45 +
          acid_L * 0.30 + ride_L * 0.35 + shaker_L * 0.20)
send_R = (perc_R * 0.45 + stab_R * 0.65 + rim_R * 0.40 + snr_R * 0.45 +
          acid_R * 0.30 + ride_R * 0.35 + shaker_R * 0.20)
send_L = eq_low_cut(send_L, freq=300)
send_R = eq_low_cut(send_R, freq=300)
rev_L = reverb_plate(send_L, decay=0.52, room=0.62, wet=1.0)
rev_R = reverb_plate(send_R, decay=0.52, room=0.66, wet=1.0)
rev_L = eq_high_shelf_biquad(rev_L, freq=9000, gain_db=-2.0)
rev_R = eq_high_shelf_biquad(rev_R, freq=9000, gain_db=-2.0)
rev_L = sidechain_compress(rev_L, kick_trigger, threshold=0.20, ratio=4.0,
                           attack_ms=2.0, release_ms=120.0)
rev_R = sidechain_compress(rev_R, kick_trigger, threshold=0.20, ratio=4.0,
                           attack_ms=2.0, release_ms=120.0)

print("OK")

# --- Niveles de mezcla -------------------------------------------------------
GAIN_KICK  = 0.94
GAIN_SNARE = 0.54
GAIN_HAT   = 0.40
GAIN_PERC  = 0.80
GAIN_BASS  = 0.44
GAIN_FX    = 0.50
GAIN_STAB  = 0.28
GAIN_RIDE  = 0.30
GAIN_PAD   = 0.11
GAIN_ACID  = 0.24
GAIN_VOCAL = 0.18
GAIN_RUMBLE = 0.22
GAIN_RIM    = 0.55
GAIN_SHAKER = 0.62
GAIN_DRONE  = 0.38
GAIN_ACC    = 0.42
GAIN_REV    = 0.24
GAIN_HOOK   = 0.30

mix_L = (kick_L * GAIN_KICK + snr_L * GAIN_SNARE + hat_L * GAIN_HAT +
         perc_L * GAIN_PERC + bass_L * GAIN_BASS + fx_L * GAIN_FX +
         stab_L * GAIN_STAB + ride_L * GAIN_RIDE + pad_L * GAIN_PAD +
         acid_L * GAIN_ACID + vocal_L * GAIN_VOCAL +
         rumble_L * GAIN_RUMBLE + rim_L * GAIN_RIM +
         shaker_L * GAIN_SHAKER + drone_L * GAIN_DRONE +
         acc_L * GAIN_ACC + rev_L * GAIN_REV + hook_L * GAIN_HOOK)
mix_R = (kick_R * GAIN_KICK + snr_R * GAIN_SNARE + hat_R * GAIN_HAT +
         perc_R * GAIN_PERC + bass_R * GAIN_BASS + fx_R * GAIN_FX +
         stab_R * GAIN_STAB + ride_R * GAIN_RIDE + pad_R * GAIN_PAD +
         acid_R * GAIN_ACID + vocal_R * GAIN_VOCAL +
         rumble_R * GAIN_RUMBLE + rim_R * GAIN_RIM +
         shaker_R * GAIN_SHAKER + drone_R * GAIN_DRONE +
         acc_R * GAIN_ACC + rev_R * GAIN_REV + hook_R * GAIN_HOOK)

# --- Export de stems (pistas sueltas, sin master) ---------------------------
print("Exportando stems... ", end='', flush=True)
STEMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stems')
os.makedirs(STEMS_DIR, exist_ok=True)
STEMS = [
    ('kick',  kick_L,  kick_R,  GAIN_KICK),
    ('snare', snr_L,   snr_R,   GAIN_SNARE),
    ('hats',  hat_L,   hat_R,   GAIN_HAT),
    ('perc',  perc_L,  perc_R,  GAIN_PERC),
    ('sub',   bass_L,  bass_R,  GAIN_BASS),
    ('fx',    fx_L,    fx_R,    GAIN_FX),
    ('stab',  stab_L,  stab_R,  GAIN_STAB),
    ('ride',  ride_L,  ride_R,  GAIN_RIDE),
    ('pad',   pad_L,   pad_R,   GAIN_PAD),
    ('acid',  acid_L,  acid_R,  GAIN_ACID),
    ('vocal', vocal_L, vocal_R, GAIN_VOCAL),
    ('rumble', rumble_L, rumble_R, GAIN_RUMBLE),
    ('rim',   rim_L,   rim_R,   GAIN_RIM),
    ('shaker', shaker_L, shaker_R, GAIN_SHAKER),
    ('drone', drone_L, drone_R, GAIN_DRONE),
    ('acc',   acc_L,   acc_R,   GAIN_ACC),
    ('rev',   rev_L,   rev_R,   GAIN_REV),
    ('hook',  hook_L,  hook_R,  GAIN_HOOK),
]
for name, L, R, g in STEMS:
    stem = np.column_stack([(L * g).astype(np.float32), (R * g).astype(np.float32)])
    sf.write(os.path.join(STEMS_DIR, f'{name}.wav'), stem, SR, subtype='PCM_24')
print(f"OK ({len(STEMS)} pistas → stems/)")

# --- Master bus --------------------------------------------------------------
print("Master bus... ", end='', flush=True)

# 0) DJ filter: high-pass automatizado en intro (0-16) y outro (152-159).
DJ_HP_CUT = breakpoint_env(TOTAL_SAMPLES, [
    (0, 520), (8, 200), (16, 20), (152, 20), (156, 220), (159, 520),
], bpm=BPM)
mix_L = moving_highpass(mix_L, DJ_HP_CUT, q=0.7)
mix_R = moving_highpass(mix_R, DJ_HP_CUT, q=0.7)

# 1) EQ master: domar sub, quitar mud (205), domar dureza (3.3k), aire suave (11k).
for ch in [mix_L, mix_R]:
    ch[:] = eq_low_cut(ch, freq=24)
    ch[:] = eq_low_shelf(ch, freq=45, gain_db=-2.0)
    ch[:] = eq_mid_boost(ch, freq=205, gain_db=-2.6, q=1.1)
    ch[:] = eq_mid_boost(ch, freq=2600, gain_db=+0.8, q=0.8)
    ch[:] = eq_mid_boost(ch, freq=3300, gain_db=-1.8, q=1.0)
    ch[:] = eq_high_shelf_biquad(ch, freq=11000, gain_db=+1.2)

# 2) Glue compressor suave.
mix_L[:] = compress(mix_L, threshold=0.72, ratio=1.4, attack_ms=20, release_ms=280)
mix_R[:] = compress(mix_R, threshold=0.72, ratio=1.4, attack_ms=20, release_ms=280)

# 2b) Saturación de master (cinta) sutil.
mix_L[:] = saturate(mix_L, drive=1.05, character='warm')
mix_R[:] = saturate(mix_R, drive=1.05, character='warm')

# 3) Graves a mono (<160 Hz) + ensanchar medios/agudos.
mix_L, mix_R = mono_low_end(mix_L, mix_R, crossover_hz=160)
mix_L, mix_R = stereo_width(mix_L, mix_R, amount=0.28)

# 4) Empuje a +7 dB hacia el limiter (poco clipping = limpio).
peak_pre = max(np.max(np.abs(mix_L)), np.max(np.abs(mix_R)), 1e-9)
target   = 10 ** (+7.0 / 20.0) / peak_pre
mix_L *= target
mix_R *= target

# 5) Soft clip suave + 5b) limiter brickwall (-0.8 dB) = fuerte pero limpio.
mix_L = soft_clip(mix_L, ceiling=0.95, knee=0.78)
mix_R = soft_clip(mix_R, ceiling=0.95, knee=0.78)
mix_L = limiter_brickwall(mix_L, threshold_db=-0.8, lookahead_ms=3.0, release_ms=120)
mix_R = limiter_brickwall(mix_R, threshold_db=-0.8, lookahead_ms=3.0, release_ms=120)

# 6) Fades de entrada/salida.
mix_L = fade_in(mix_L,  1.5)
mix_R = fade_in(mix_R,  1.5)
mix_L = fade_out(mix_L, 4.0)
mix_R = fade_out(mix_R, 4.0)

# 7) Brickwall final a -0.7 dBFS.
mix_L = limiter_brickwall(mix_L, threshold_db=-0.7, lookahead_ms=3.0, release_ms=120)
mix_R = limiter_brickwall(mix_R, threshold_db=-0.7, lookahead_ms=3.0, release_ms=120)

print("OK")

# --- Export final + métricas -------------------------------------------------
stereo  = np.column_stack([mix_L.astype(np.float32), mix_R.astype(np.float32)])
peak_db = 20 * np.log10(np.max(np.abs(stereo)) + 1e-10)
rms_db  = 20 * np.log10(np.sqrt(np.mean(stereo**2)) + 1e-10)

output_file = '418-hypnotic-tea.wav'
sf.write(output_file, stereo, SR, subtype='PCM_24')

duration_s = TOTAL_SAMPLES / SR
mm, ss = divmod(duration_s, 60)
print(f"\n✅ Exportado: {output_file}")
print(f"   {BARS} barras  |  {BPM} BPM  |  {int(mm)}:{ss:04.1f}  |  44.1kHz / 24-bit estéreo")
print(f"   Peak: {peak_db:+.1f} dBFS   RMS: {rms_db:+.1f} dBFS")
print(f"   Reproducir: ffplay {output_file}")
