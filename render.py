"""
418 - hypnotic tea
HARD GROOVE HIPNÓTICO 142 BPM, 160 barras (~4:30) → WAV estéreo 24-bit.
Percusión protagonista (samples + sub rodante) + acid monolítico (1 patrón,
evoluciona SOLO por filtro). Sin drama EDM: transiciones casi imperceptibles.

Estructura: intro 0-31 (tool-y, DJ) / groove-in 32-47 / main 48-95 (núcleo
monolítico) / break 96-103 (dip sutil, kick rueda) / rebuild 104-111 /
peak 112-143 / outro 144-159 (drumcéntrico).

Flujo del script (de arriba a abajo):
  1. Constantes de tempo/grid y utilidades para colocar audio en el timeline.
  2. Carga de samples (kick/hat/snare/perc) + síntesis de sonidos (sub, acid,
     stab, ride, pad, vocal, atmósfera).
  3. Secuenciación barra a barra: escribe cada hit en su buffer de capa.
  4. Procesado por bus: EQ/comp/sidechain/reverb por capa + envolventes de
     energía (breakpoint_env) que activan/apagan capas según la sección.
  5. Mezcla, export de stems y cadena de master → WAV final.

Uso: venv/bin/python render.py
"""
import os
import numpy as np
import soundfile as sf

# Motor DSP propio (engine/): efectos de mezcla, generadores de atmósfera y
# helpers de automatización. Sin IA: todo es numpy/scipy.
from engine.fx import (
    compress, sidechain_compress, reverb_plate, saturate, delay_pingpong,
    eq_low_cut, eq_lp, eq_low_shelf, eq_high_shelf_biquad, eq_mid_boost,
    stereo_width, mono_low_end, limiter_brickwall, soft_clip, fade_in, fade_out
)
from engine.atmos import sub_boom, reverse_swell, rumble_hit, atmos_drone, shaker, rim
from engine.automation import (
    rng, humanize_pos, humanize_vel,
    breakpoint_env, lfo, moving_lowpass, moving_highpass, reverb_space
)

RND = rng(42)  # generador aleatorio con semilla fija → render reproducible

# --- Tempo y rejilla rítmica -------------------------------------------------
SR     = 44100          # sample rate (Hz)
BPM    = 142.0          # tempo
BARS   = 160            # nº de compases
SPB    = 16             # steps por compás (rejilla de semicorcheas: 16 = 4/4)
STEP_S = (60.0 / BPM) / 4.0   # duración de un step en segundos (1 semicorchea)

TOTAL_STEPS   = BARS * SPB
TOTAL_SAMPLES = int(TOTAL_STEPS * STEP_S * SR) + SR  # +1s de cola para reverbs

SWING = 0.525          # >0.5 retrasa los steps impares = swing/groove

def spos(step):
    # step (semicorchea) → índice de sample en el buffer. Sin swing.
    return int(step * STEP_S * SR)

def spos_sw(step):
    # Igual que spos pero aplica swing: empuja los steps impares un poco tarde.
    base = step * STEP_S * SR
    if step % 2 == 1:
        base += (SWING - 0.5) * 2.0 * STEP_S * SR
    return int(base)

def place(buf, sample, pos, gain=1.0):
    # Suma un sample mono dentro de un buffer en la posición pos (recortando
    # si se sale del final). Mezcla aditiva = sumar capas sobre el mismo buffer.
    n = len(sample)
    end = min(pos + n, len(buf))
    if end <= pos:
        return
    buf[pos:end] += sample[:end - pos] * gain

# --- Carga y preparación de samples -----------------------------------------
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples')

def load_sample(rel_path, peak=0.9, trim_db=-60.0, fade_out_ms=4.0):
    # Lee un WAV, lo pasa a mono, lo resamplea a SR, recorta el silencio final
    # (trim_db), normaliza al pico deseado y aplica un micro fade-out anticlic.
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
    # Acorta un sample a keep_ms con fade de salida. Para versiones "cerradas"
    # (p.ej. kick más corto en el upbeat, hats/snare apretados).
    n = int(keep_ms * 0.001 * SR)
    if n >= len(sample):
        return sample.copy()
    out = sample[:n].copy()
    nf = min(int(fade_ms * 0.001 * SR), n)
    out[-nf:] *= np.linspace(1.0, 0.0, nf)
    return out

def load_loop(rel_path, bars=4, peak=0.9):
    # Carga un loop estéreo y lo estira/comprime por interpolación para que
    # encaje EXACTO en `bars` compases a nuestro BPM (time-stretch tonto).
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

print("Cargando samples... ", end='', flush=True)

# Kick: versión larga en el downbeat, versión corta en el upbeat = groove.
KICK_DN = load_sample('kik/dtdk_kick_bong.wav', peak=0.95)
KICK_UP = short_tail(KICK_DN, keep_ms=140)

# Hi-hats: una abierta (O) y una cerrada (C).
HAT_O = load_sample('hat/dtdk_hat_napoli.wav', peak=0.85)
HAT_C = short_tail(load_sample('hat/dtdk_hat_press.wav', peak=0.80), keep_ms=55)

# Snare: golpe principal (open) y ghost notes apretadas (closed).
SNARE_OPEN   = load_sample('snare/dtdk_snare_rope.wav', peak=0.88)
SNARE_CLOSED = short_tail(load_sample('snare/dtdk_snare_passion.wav', peak=0.88),
                          keep_ms=90)

# Loop de percusión que rueda bajo todo el groove.
PERC_LOOP_L, PERC_LOOP_R = load_loop('percus/143bpm.wav', bars=4, peak=0.90)

BAR_S = SPB * STEP_S   # duración de un compás en segundos

def _make_pad_stereo(bars=4):
    # Pad sintético: triadas (110/164/220 Hz) con varias voces ligeramente
    # desafinadas (detune) y repartidas L/R para dar anchura y movimiento.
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

# --- Síntesis de sonidos (todo generado por fórmula, no samples) ------------
SUB_BOOM = sub_boom(freq=41.0, duration=1.8, decay=1.0, drive=1.4)  # golpe grave
RSWELL_1 = reverse_swell(duration=1 * BAR_S, f_center=4000)         # swell inverso al peak

def sub_note(freq=55.0, dur=0.17, decay=0.42, drive=1.35):
    # Sub-bass rodante: seno con envolvente exponencial corta + saturación
    # tanh. Es el "roll" largo de graves; el kick aporta el punch corto.
    n = int(dur * SR); t = np.arange(n) / SR
    env = np.exp(-t / decay)
    a = int(0.004 * SR)
    if a < n: env[:a] *= np.linspace(0.0, 1.0, a)
    sig = np.sin(2 * np.pi * freq * t) * env
    return np.tanh(sig * drive) / np.tanh(drive)
SUB = sub_note(freq=55.0)

RUMBLE     = rumble_hit(freq=55.0, duration=1.3, decay=0.95, drive=1.3)  # cola grave bajo el kick
RIM_S      = rim(freq=300.0)            # rimshot percusivo
SHAKER_S   = shaker(duration=0.05, tilt=0.2)   # shaker corto (ruido filtrado)
DRONE_LOOP = atmos_drone(duration=8 * BAR_S, root=55.0, intervals=(0, 7, 12),
                         cutoff=600.0, brightness=0.0)  # drone armónico de fondo

def synth_stab(freqs=(220.0, 329.63), dur=0.16):
    # Stab corto por FM (modulación de frecuencia) sobre 2 notas, env rápida
    # + saturación. Acento rítmico metálico en main/peak.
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
    # Ride/plato: suma de parciales inarmónicos + ruido, env corta. Brillo en
    # el agudo que sostiene la energía en el peak.
    n = int(dur * SR); t = np.arange(n) / SR
    partials = [703, 1103, 1557, 2217, 3175]
    sig = sum(np.sin(2 * np.pi * f * t) * (0.45 / (i + 1)) for i, f in enumerate(partials))
    noise = RND.standard_normal(n) * 0.25
    env = np.exp(-t / 0.055)
    sig = (sig + noise) * env
    return sig * (0.88 / (np.max(np.abs(sig)) + 1e-12))

STAB = synth_stab()
RIDE = synth_ride()

def synth_acid_note(freq, accent=False):
    # Voz ACID estilo 303 = ÚNICO elemento melódico del tema.
    # saw+tri+sub → filtro pasa-bajos resonante (SVF) con envolvente de cutoff
    # (el "wow" característico) → VCA. `accent` abre más el filtro y pega más
    # fuerte. El barrido de cutoff por nota es lo que da el carácter acid.
    dur = 0.26
    n = int(dur * SR); t = np.arange(n) / SR
    saw = 2.0 * (t * freq % 1.0) - 1.0                       # diente de sierra
    tri = 2.0 * np.abs(2.0 * (t * freq % 1.0) - 1.0) - 1.0   # triangular
    sub = np.sin(2.0 * np.pi * freq * t)                     # seno (sub)
    src = saw * 0.28 + tri * 0.34 + sub * 0.46               # oscilador mezclado
    cutoff_peak = 1100.0 if accent else 720.0
    f_decay     = 0.13   if accent else 0.09
    cutoff_env  = 150.0 + (cutoff_peak - 150.0) * np.exp(-t / f_decay)  # filtro abre y cae
    resonance   = 1.15
    # Filtro de variable de estado (SVF) muestra a muestra con cutoff variable.
    out = np.zeros(n)
    low = band = 0.0
    for i in range(n):
        F    = min(2.0 * np.sin(np.pi * cutoff_env[i] / SR), 0.99)
        low += F * band
        high = src[i] - low - band / resonance
        band += F * high
        out[i] = low   # salida = paso-bajo
    vca_decay = 0.16 if accent else 0.11
    vca = np.exp(-t / vca_decay) * (1.25 if accent else 1.0)  # envolvente de amplitud
    a = int(0.005 * SR)
    if a < n: vca[:a] *= np.linspace(0, 1, a)                 # micro-ataque anticlic
    out *= vca
    out = np.tanh(out * 1.4) / np.tanh(1.4)                   # saturación suave
    return out * (0.9 / (np.max(np.abs(out)) + 1e-12))        # normaliza

# Notas usadas (Hz) y caché: pre-renderiza cada nota × (normal, acento) una
# sola vez para no re-sintetizar en el bucle de secuenciación.
ACID_FREQS = {'A2': 110.00, 'C3': 130.81, 'D3': 146.83,
              'E3': 164.81, 'G3': 196.00,  'Bb2': 116.54}
print("\nPrecocinando acid notes... ", end='', flush=True)
ACID_NOTE = {(nm, ac): synth_acid_note(hz, accent=ac)
             for nm, hz in ACID_FREQS.items() for ac in (False, True)}
print("OK")
# Patrón principal (1 compás, 16 steps): (step, nota, acento). Es el ÚNICO
# patrón de toda la pista — la evolución viene del filtro, no de las notas
# (hipnosis = repetición). ACID_SPARSE es la versión rala de intro/break.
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
    # Vocal chop sintético: serie armónica + ruido, formantes vía eq_mid_boost
    # (570/840 Hz) para imitar una vocal. Textura atmosférica, no melódica.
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

# --- Buffers por capa --------------------------------------------------------
# Una pareja L/R de silencio por instrumento. La secuenciación suma hits aquí;
# luego cada par se procesa por separado (bus) antes de la mezcla final.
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

def tile_loop(bufL, bufR, loopL, loopR, start_bar, end_bar, gain=1.0):
    # Repite (tile) un loop estéreo desde start_bar hasta end_bar.
    s = spos(start_bar * SPB)
    e = min(spos(end_bar * SPB), TOTAL_SAMPLES)
    nl = len(loopL)
    pos = s
    while pos < e:
        n = min(nl, e - pos)
        bufL[pos:pos + n] += loopL[:n] * gain
        bufR[pos:pos + n] += loopR[:n] * gain
        pos += n

# Capas continuas (no por step): percusión, pad y drone se extienden por tramos.
tile_loop(perc_L, perc_R, PERC_LOOP_L, PERC_LOOP_R, 16, 152, gain=1.0)
tile_loop(pad_L,  pad_R,  PAD_LOOP_L,  PAD_LOOP_R,  48, 144, gain=1.0)
tile_loop(drone_L, drone_R, DRONE_LOOP, DRONE_LOOP, 48, 144, gain=1.0)

def place_stereo(bufL, bufR, mono, pos, gain=1.0, pan=0.0):
    # Coloca un sample mono en L/R con paneo (pan -1..+1) por atenuación de canal.
    n = len(mono)
    e = min(pos + n, TOTAL_SAMPLES)
    if e <= pos:
        return
    gl = gain * (1.0 - max(0.0, pan) * 0.5)
    gr = gain * (1.0 - max(0.0, -pan) * 0.5)
    bufL[pos:e] += mono[:e - pos] * gl
    bufR[pos:e] += mono[:e - pos] * gr

def place_at_bar(bufL, bufR, mono, bar, gain=1.0, pan=0.0):
    # Coloca un sample al inicio del compás `bar`.
    place_stereo(bufL, bufR, mono, spos(bar * SPB), gain, pan)

def place_end_at_bar(bufL, bufR, mono, end_bar, gain=1.0):
    # Coloca un sample de modo que TERMINE justo al inicio de end_bar (para
    # swells/risers que desembocan en un drop).
    e = spos(end_bar * SPB)
    n = len(mono)
    s = max(0, e - n)
    seg = mono[-(e - s):]
    bufL[s:e] += seg * gain
    bufR[s:e] += seg * gain * 0.97

# Único gesto de transición que queda (resto de FX EDM eliminados): lift sutil
# al entrar el peak en el compás 112.
place_at_bar(fx_L, fx_R, SUB_BOOM, 112, 0.22)
place_end_at_bar(fx_L, fx_R, RSWELL_1, 112, 0.15)

print(f"Secuenciando {BARS} barras... ", end='', flush=True)

# --- Mapa de secciones (qué compases son qué) -------------------------------
def in_intro(bar):    return bar < 32
def in_groovein(bar): return 32 <= bar < 48
def in_main(bar):     return 48 <= bar < 96
def in_break(bar):    return 96 <= bar < 104
def in_rebuild(bar):  return 104 <= bar < 112
def in_peak(bar):     return 112 <= bar < 144
def in_outro(bar):    return bar >= 144

def in_groove(bar):
    # Tramo con backbeat/percusión "completa".
    return (in_groovein(bar) or in_main(bar) or in_rebuild(bar) or in_peak(bar))

STOP_KICK_BARS = (95,)   # único silencio de kick (tensión antes del break)
# Barras pares donde el acid calla 1 compás justo antes de cambiar de sección
# (antes de main 48, break 96 y peak 112) = respiro que rompe la monotonía.
ACID_SKIP_BARS = (46, 94, 110)

# --- Bucle de secuenciación: escribe cada compás en los buffers -------------
for bar in range(BARS):
    gs      = bar * SPB          # step global donde empieza este compás
    IS_FILL = (bar % 8 == 7)     # cada 8 compases, último = fill

    # KICK 4x4 + RUMBLE: el kick rueda casi toda la pista (downbeat largo,
    # upbeat corto). Los 2 primeros compases hacen fade-in de ganancia.
    kgain = min(1.0, 0.80 + 0.10 * bar) if bar < 2 else 1.0
    if bar not in STOP_KICK_BARS:
        for s in (0, 4, 8, 12):
            smp = KICK_DN if s in (0, 8) else KICK_UP
            place(kick_L, smp, spos(gs + s), kgain)
            place(kick_R, smp, spos(gs + s), kgain)
        for s in (0, 4, 8, 12):
            place(rumble_L, RUMBLE, spos(gs + s), 0.85)
            place(rumble_R, RUMBLE, spos(gs + s), 0.85)

    # SUB rodante en los off-beats. Su ganancia depende de la sección
    # (crece en rebuild, máximo en peak, decae en outro).
    sub_gain = 0.0
    if in_intro(bar) and bar >= 16:
        sub_gain = min(0.85, 0.40 + 0.06 * (bar - 16))
    elif in_groovein(bar) or in_main(bar):
        sub_gain = 0.92
    elif in_break(bar):
        sub_gain = 0.85
    elif in_rebuild(bar):
        sub_gain = min(0.98, 0.85 + 0.016 * (bar - 104))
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

    # HI-HATS: cerradas en las 16 (con drops aleatorios y humanize de
    # posición/velocidad = sensación humana), abiertas en los off-beats.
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

    # SNARE: backbeat en steps 4 y 12, ghost notes aleatorias, y fill al final
    # de cada frase de 8 compases. Fuera del break.
    if in_groove(bar):
        for st in (4, 12):
            pb = humanize_pos(spos(gs + st), 1.5, RND)
            place(snr_L, SNARE_OPEN, pb, humanize_vel(0.60, 0.06, RND) * 0.97)
            place(snr_R, SNARE_OPEN, pb, humanize_vel(0.60, 0.06, RND))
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

    # RIM cada 3 steps (polirritmia que cruza el 4/4) paneado alternando L/R,
    # + SHAKER en todas las semicorcheas. Dan movimiento estéreo y groove.
    if in_groove(bar):
        for st in range(16):
            if (gs + st) % 3 == 0:
                pr  = humanize_pos(spos_sw(gs + st), 2.0, RND)
                pan = 0.5 if ((gs + st) // 3) % 2 == 0 else -0.5
                place_stereo(rim_L, rim_R, RIM_S, pr,
                             gain=humanize_vel(0.50, 0.06, RND), pan=pan)
        for st in range(16):
            # Drop ~22% en los off-steps = ralea el shaker, deja respirar el agudo
            # (antes sonaba en las 16 + ganancia alta = embarrado).
            if st % 2 == 1 and RND.random() < 0.22:
                continue
            ps  = humanize_pos(spos_sw(gs + st), 2.5, RND)
            vsh = humanize_vel(0.30 if st % 2 == 0 else 0.20, 0.05, RND)
            pan = 0.4 if st % 2 == 0 else -0.4
            place_stereo(shaker_L, shaker_R, SHAKER_S, ps, gain=vsh, pan=pan)

    # STAB: más denso cuanto más intensa la sección (1 hit en rebuild → 4 en peak).
    if in_main(bar) or in_rebuild(bar) or in_peak(bar):
        if in_peak(bar):
            stab_steps, stab_gain = (2, 6, 10, 14), 0.85
        elif in_rebuild(bar):
            stab_steps, stab_gain = (2,), 0.60
        else:
            stab_steps, stab_gain = (2, 10), 0.70
        for st in stab_steps:
            place_stereo(stab_L, stab_R, STAB, spos(gs + st), gain=stab_gain)

    # ACID (melodía): mismo patrón siempre; solo cambia la ganancia y si usa el
    # patrón denso o el ralo. Se coloca en compases pares (cada 2 barras).
    # Micro-variación para matar la monotonía en 4:30 sin perder la hipnosis:
    #   - swing: alinea el acid con hats/rim/shaker (todos van con spos_sw).
    #   - thin: cada 16 barras adelgaza (salta notas no acentuadas).
    #   - skip: 1 barra de silencio justo antes de cada sección = respiro.
    if bar % 2 == 0 and bar not in ACID_SKIP_BARS:
        ag = pat = None
        if in_intro(bar) and bar >= 24:
            ag, pat = 0.45, ACID_SPARSE
        elif in_groovein(bar):
            ag, pat = 0.62, ACID_PATTERN
        elif in_main(bar):
            ag, pat = 0.82, ACID_PATTERN
        elif in_break(bar):
            ag, pat = 0.50, ACID_SPARSE
        elif in_rebuild(bar):
            ag, pat = 0.85, ACID_PATTERN
        elif in_peak(bar):
            ag, pat = 0.94, ACID_PATTERN
        if pat is not None:
            thin = (bar % 16 == 14)
            for st, note, acc in pat:
                if thin and not acc and (st % 3 == 0):
                    continue
                p = spos_sw(gs + st)
                place(acid_L, ACID_NOTE[(note, acc)], p, ag)
                place(acid_R, ACID_NOTE[(note, acc)], p, ag)

    # RIDE: en las 16 durante el peak (drive constante), en las negras en el resto.
    if in_main(bar) or in_rebuild(bar) or in_peak(bar):
        if in_peak(bar):
            for st in range(16):
                place_stereo(ride_L, ride_R, RIDE, spos(gs + st),
                             gain=0.70 if st % 2 == 0 else 0.45)
        else:
            rg = 0.60 if in_rebuild(bar) else 0.55
            for st in (0, 4, 8, 12):
                place_stereo(ride_L, ride_R, RIDE, spos(gs + st), gain=rg)

# VOCAL chop: hits puntuales al inicio de secciones clave (marcan transiciones).
_VOCAL_HITS = {
    48: 0.22, 64: 0.20, 80: 0.20,
    96: 0.30, 112: 0.28, 128: 0.24, 136: 0.20,
}
for _vbar, _vg in _VOCAL_HITS.items():
    place_stereo(vocal_L, vocal_R, VOCAL, spos(_vbar * SPB), gain=_vg)

print("OK")
print("Procesando buses... ", end='', flush=True)

# --- Envolventes de energía por capa ----------------------------------------
# breakpoint_env construye una curva de ganancia (0..1) a lo largo de todo el
# tema interpolando puntos (compás, valor). Multiplicar un buffer por su curva
# = automatizar el fade-in/out de esa capa según la sección. Así se "arregla"
# la estructura sin tocar la secuenciación: la mezcla respira por secciones.
HAT_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.4), (16, 0.7), (32, 0.9), (48, 1.0),
    (96, 0.85), (112, 1.0), (144, 0.85),
], bpm=BPM)

PERC_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (16, 0.60), (48, 0.92), (96, 0.80),
    (112, 1.0), (144, 0.50), (159, 0.0),
], bpm=BPM)

STAB_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (48, 0.80), (96, 0.0), (104, 0.70), (112, 1.0), (144, 0.0),
], bpm=BPM)

RIDE_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (48, 0.75), (96, 0.0), (104, 0.80), (112, 1.0), (144, 0.0),
], bpm=BPM)

PAD_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (46, 0.0), (48, 0.60), (96, 0.45), (112, 0.45), (144, 0.0),
], bpm=BPM)

ACID_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (24, 0.35), (32, 0.62), (48, 0.88), (96, 0.60),
    (104, 0.85), (112, 1.0), (144, 0.45), (159, 0.0),
], bpm=BPM)

# Cutoff del filtro del ACID a lo largo del tema = SU forma de evolucionar.
# Abre lento de intro a peak (más brillo/agresividad) y se cierra en el break.
ACID_CUT = breakpoint_env(TOTAL_SAMPLES, [
    (0, 600), (24, 850), (32, 1100), (48, 1500), (80, 2000),
    (95, 2100), (96, 950), (104, 1200), (112, 3600), (140, 4200),
    (144, 1100), (159, 500),
], bpm=BPM)
# LFO triangular (4 compases) que mece el cutoff = wobble vivo, no estático.
ACID_WOB = lfo(TOTAL_SAMPLES, rate_bars=4.0, depth=320, center=0.0,
               shape='tri', bpm=BPM)
ACID_CUTOFF = np.clip(ACID_CUT + ACID_WOB, 360, 5000)  # curva final (acotada)

VOCAL_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (48, 0.70), (96, 0.85), (112, 0.88), (144, 0.0),
], bpm=BPM)

RUMBLE_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (20, 0.0), (32, 0.55), (48, 0.85), (96, 0.80),
    (112, 1.0), (144, 0.50), (157, 0.0),
], bpm=BPM)

RIM_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (32, 0.60), (48, 0.90), (96, 0.50), (112, 1.0), (144, 0.0),
], bpm=BPM)

SHAKER_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (32, 0.50), (48, 0.85), (96, 0.70), (112, 1.0), (144, 0.0),
], bpm=BPM)

DRONE_ENERGY = breakpoint_env(TOTAL_SAMPLES, [
    (0, 0.0), (46, 0.0), (48, 0.60), (96, 0.55), (112, 0.60), (144, 0.0),
], bpm=BPM)

# Cutoff del shaker mecido por un LFO lento (8 compases) = brillo respirante.
SHAKER_CUT = np.clip(lfo(TOTAL_SAMPLES, rate_bars=8.0, depth=3000, center=9500,
                         shape='sin', bpm=BPM), 5500, 13000)

# --- Procesado por bus -------------------------------------------------------
# Cada capa pasa por su cadena: low-cut para limpiar graves, EQ para tallar el
# timbre, saturación para densidad, comp para pegada y reverb/delay para
# espacio. El sidechain con kick_trigger hace "respirar" las capas al ritmo
# del bombo (deja sitio al kick y al sub).

# KICK: punch corto. Click 3.4k para que pegue en PA, LP a 5.5k, low-mid limpio.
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

# Señal disparadora del sidechain: mezcla mono del kick ya procesado.
kick_trigger = (kick_L + kick_R) * 0.5

# Eco ping-pong del kick (dotted 1/8) filtrado y duckeado por el propio kick:
# añade groove sin emborronar los graves.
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

# HATS: aire arriba, hueco en 1.2k para que no enmascaren, comp para control.
for ch in [hat_L, hat_R]:
    ch[:] = eq_high_shelf_biquad(ch, freq=9500, gain_db=+2.5)
    ch[:] = eq_mid_boost(ch,      freq=1200, gain_db=-2.5, q=1.2)
    ch[:] = eq_mid_boost(ch,      freq=5000, gain_db=+1.0, q=2.0)
    ch[:] = compress(ch, threshold=0.55, ratio=2.5, attack_ms=2.5, release_ms=55)
hat_L[:] *= HAT_ENERGY
hat_R[:] *= HAT_ENERGY

# PERC loop: limpia graves, snap en agudos, satura, comp y sidechain al kick.
# Luego delay ping-pong + reverb corta para profundidad.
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

# SNARE: cuerpo en 220, crack en 3.2k, aire en 6.5k (rellena la zona 2-5k).
for ch in [snr_L, snr_R]:
    ch[:] = eq_low_cut(ch, freq=180)
    ch[:] = eq_mid_boost(ch, freq=220,  gain_db=+2.0, q=1.2)
    ch[:] = eq_mid_boost(ch, freq=3200, gain_db=+2.5, q=1.4)
    ch[:] = eq_high_shelf_biquad(ch, freq=6500, gain_db=+2.0)
    ch[:] = compress(ch, threshold=0.40, ratio=4.0, attack_ms=1.0, release_ms=50)

# SUB: pasa-bajos a 175 Hz (solo graves) + sidechain DURO al kick (ratio 12)
# para que kick y sub no se peleen por el rango bajo = graves limpios en club.
for ch in [bass_L, bass_R]:
    ch[:] = eq_low_cut(ch, freq=33)
    ch[:] = eq_low_shelf(ch, freq=60, gain_db=+1.5)
    ch[:] = eq_lp(ch, freq=175)
    ch[:] = compress(ch, threshold=0.34, ratio=4.0, attack_ms=6.0, release_ms=90, makeup_db=1.0)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.16, ratio=12.0,
                                attack_ms=0.5, release_ms=105.0)

# FX (boom/swell del peak): reverb plate generosa para que llene el momento.
for ch in [fx_L, fx_R]:
    ch[:] = eq_low_shelf(ch, freq=60, gain_db=+1.5)
    ch[:] = compress(ch, threshold=0.55, ratio=2.5, attack_ms=3, release_ms=140)
fx_L[:] = reverb_plate(fx_L, decay=0.45, room=0.55, wet=0.22)
fx_R[:] = reverb_plate(fx_R, decay=0.45, room=0.58, wet=0.26)

# STAB: saturado y comprimido, sidechain al kick, reverb corta. Acento seco.
for ch in [stab_L, stab_R]:
    ch[:] = eq_low_cut(ch, freq=200)
    ch[:] = eq_mid_boost(ch, freq=400,  gain_db=-2.0, q=1.0)
    ch[:] = saturate(ch, drive=1.8, character='warm')
    ch[:] = compress(ch, threshold=0.35, ratio=5.0, attack_ms=1.0, release_ms=60)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.25, ratio=5.0,
                                attack_ms=1.0, release_ms=50.0)
stab_L[:] = reverb_space(stab_L, predelay_ms=8,  decay=0.22, room=0.28, damping=0.75, wet=0.12)
stab_R[:] = reverb_space(stab_R, predelay_ms=12, decay=0.22, room=0.30, damping=0.75, wet=0.12)
stab_L[:] *= STAB_ENERGY
stab_R[:] *= STAB_ENERGY

# RIDE: solo agudos (low-cut 2k) + brillo. Sostiene la energía arriba.
for ch in [ride_L, ride_R]:
    ch[:] = eq_low_cut(ch, freq=2000)
    ch[:] = eq_high_shelf_biquad(ch, freq=8000, gain_db=+3.0)
    ch[:] = compress(ch, threshold=0.50, ratio=2.5, attack_ms=3.0, release_ms=60)
ride_L[:] *= RIDE_ENERGY
ride_R[:] *= RIDE_ENERGY

# PAD: filtrado oscuro (LP 1.2k) + reverb larga = colchón armónico al fondo.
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

# ACID bus: aquí ocurre la magia hipnótica. moving_lowpass aplica la curva
# ACID_CUTOFF (env + LFO) a TODA la pista → el patrón fijo "evoluciona" solo
# por filtro. Más saturación, dub delay sidechained y reverb mínima.
for ch in [acid_L, acid_R]:
    ch[:] = eq_low_cut(ch, freq=50)
    ch[:] = eq_low_shelf(ch, freq=90, gain_db=+2.5)
    ch[:] = eq_mid_boost(ch, freq=700, gain_db=-2.0, q=1.2)
    ch[:] = compress(ch, threshold=0.32, ratio=6.0, attack_ms=2.0, release_ms=80)
    ch[:] = sidechain_compress(ch, kick_trigger, threshold=0.18, ratio=8.0,
                                attack_ms=0.5, release_ms=90.0)
acid_L[:] = moving_lowpass(acid_L, ACID_CUTOFF, q=0.75)   # filtro vivo automatizado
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

# VOCAL: reverb plate muy húmeda = lejano, fantasmal, no protagonista.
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

# RIM: delay ping-pong (1/8) duckeado = rebotes estéreo rítmicos.
for ch in [rim_L, rim_R]:
    ch[:] = eq_low_cut(ch, freq=250)
    ch[:] = eq_mid_boost(ch, freq=1800, gain_db=+2.0, q=1.0)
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

# SHAKER: filtro móvil (SHAKER_CUT) que respira lento = textura viva en agudos.
for ch in [shaker_L, shaker_R]:
    ch[:] = eq_low_cut(ch, freq=2000)
    ch[:] = compress(ch, threshold=0.50, ratio=2.5, attack_ms=1.0, release_ms=40)
shaker_L[:] = moving_lowpass(shaker_L, SHAKER_CUT, q=0.70)
shaker_R[:] = moving_lowpass(shaker_R, SHAKER_CUT, q=0.70)
shaker_L[:] = sidechain_compress(shaker_L, kick_trigger, threshold=0.30, ratio=3.0,
                                 attack_ms=1.0, release_ms=50.0)
shaker_R[:] = sidechain_compress(shaker_R, kick_trigger, threshold=0.30, ratio=3.0,
                                 attack_ms=1.0, release_ms=50.0)
shaker_L[:] *= SHAKER_ENERGY
shaker_R[:] *= SHAKER_ENERGY

# DRONE: muy oscuro (LP 600) + reverb = zumbido armónico subliminal de fondo.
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

print("OK")

# --- Niveles de mezcla (balance relativo de cada capa) ----------------------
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
GAIN_RUMBLE = 0.30
GAIN_RIM    = 0.55
GAIN_SHAKER = 0.9
GAIN_DRONE  = 0.38

# Suma ponderada de todas las capas = mezcla estéreo final (pre-master).
mix_L = (kick_L * GAIN_KICK + snr_L * GAIN_SNARE + hat_L * GAIN_HAT +
         perc_L * GAIN_PERC + bass_L * GAIN_BASS + fx_L * GAIN_FX +
         stab_L * GAIN_STAB + ride_L * GAIN_RIDE + pad_L * GAIN_PAD +
         acid_L * GAIN_ACID + vocal_L * GAIN_VOCAL +
         rumble_L * GAIN_RUMBLE + rim_L * GAIN_RIM +
         shaker_L * GAIN_SHAKER + drone_L * GAIN_DRONE)
mix_R = (kick_R * GAIN_KICK + snr_R * GAIN_SNARE + hat_R * GAIN_HAT +
         perc_R * GAIN_PERC + bass_R * GAIN_BASS + fx_R * GAIN_FX +
         stab_R * GAIN_STAB + ride_R * GAIN_RIDE + pad_R * GAIN_PAD +
         acid_R * GAIN_ACID + vocal_R * GAIN_VOCAL +
         rumble_R * GAIN_RUMBLE + rim_R * GAIN_RIM +
         shaker_R * GAIN_SHAKER + drone_R * GAIN_DRONE)

# --- Export de stems --------------------------------------------------------
# Cada capa (ya con su ganancia de mezcla) se guarda suelta en stems/ para
# poder remezclar/DJ fuera. Son las pistas individuales, sin master.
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
]
for name, L, R, g in STEMS:
    stem = np.column_stack([(L * g).astype(np.float32), (R * g).astype(np.float32)])
    sf.write(os.path.join(STEMS_DIR, f'{name}.wav'), stem, SR, subtype='PCM_24')
print(f"OK ({len(STEMS)} pistas → stems/)")

# --- Master bus -------------------------------------------------------------
# Cadena de masterización sobre la mezcla completa, en orden:
print("Master bus... ", end='', flush=True)

# 0) DJ FILTER: high-pass automatizado en intro (0-16) y outro (152-159). Con
#    cutoff alto recorta los graves para mezclar la pista de entrada/salida
#    sobre otro track (uso real de DJ); en el cuerpo (16-152) el filtro está
#    abierto a 20 Hz = pasa todo, no toca el sonido.
DJ_HP_CUT = breakpoint_env(TOTAL_SAMPLES, [
    (0, 520), (8, 200), (16, 20), (152, 20), (156, 220), (159, 520),
], bpm=BPM)
mix_L = moving_highpass(mix_L, DJ_HP_CUT, q=0.7)
mix_R = moving_highpass(mix_R, DJ_HP_CUT, q=0.7)

# 1) EQ master: domar sub (low-cut 24 + shelf -2), quitar mud (205 Hz),
#    presencia (2.6k) y aire (11k). Va ANTES del comp.
for ch in [mix_L, mix_R]:
    ch[:] = eq_low_cut(ch, freq=24)
    ch[:] = eq_low_shelf(ch, freq=45, gain_db=-2.0)
    ch[:] = eq_mid_boost(ch, freq=205, gain_db=-2.6, q=1.1)
    ch[:] = eq_mid_boost(ch, freq=2600, gain_db=+1.2, q=0.8)
    ch[:] = eq_high_shelf_biquad(ch, freq=11000, gain_db=+2.5)

# 2) Glue compressor suave (ratio 1.4) que pega la mezcla sin aplastar.
mix_L[:] = compress(mix_L, threshold=0.72, ratio=1.4, attack_ms=20, release_ms=280)
mix_R[:] = compress(mix_R, threshold=0.72, ratio=1.4, attack_ms=20, release_ms=280)

# 3) Graves a mono (por debajo de 160 Hz) + ensanchar el estéreo de los medios/agudos.
mix_L, mix_R = mono_low_end(mix_L, mix_R, crossover_hz=160)
mix_L, mix_R = stereo_width(mix_L, mix_R, amount=0.28)

# 4) Empujar el nivel hacia el limiter (+9 dB sobre el pico actual = loudness).
#    Hard groove de club pide RMS denso (~-8/-9 dBFS); el soft_clip + brickwall
#    de abajo absorben los picos extra sin reventar.
peak_pre = max(np.max(np.abs(mix_L)), np.max(np.abs(mix_R)), 1e-9)
target   = 10 ** (+9.0 / 20.0) / peak_pre
mix_L *= target
mix_R *= target

# 5) Soft clip: redondea los picos antes del limiter (más fuerte, menos feo).
mix_L = soft_clip(mix_L, ceiling=0.97, knee=0.86)
mix_R = soft_clip(mix_R, ceiling=0.97, knee=0.86)

# 6) Fades de entrada/salida del tema.
mix_L = fade_in(mix_L,  1.5)
mix_R = fade_in(mix_R,  1.5)
mix_L = fade_out(mix_L, 4.0)
mix_R = fade_out(mix_R, 4.0)

# 7) Brickwall limiter a -0.7 dBFS: techo final, nada pasa de ahí.
mix_L = limiter_brickwall(mix_L, threshold_db=-0.7, lookahead_ms=3.0, release_ms=120)
mix_R = limiter_brickwall(mix_R, threshold_db=-0.7, lookahead_ms=3.0, release_ms=120)

print("OK")

# --- Export final + métricas ------------------------------------------------
stereo  = np.column_stack([mix_L.astype(np.float32), mix_R.astype(np.float32)])
peak_db = 20 * np.log10(np.max(np.abs(stereo)) + 1e-10)            # pico (dBFS)
rms_db  = 20 * np.log10(np.sqrt(np.mean(stereo**2)) + 1e-10)       # loudness aprox (dBFS)

output_file = '418-hypnotic-tea.wav'
sf.write(output_file, stereo, SR, subtype='PCM_24')

duration_s = TOTAL_SAMPLES / SR
mm, ss = divmod(duration_s, 60)
print(f"\n✅ Exportado: {output_file}")
print(f"   {BARS} barras  |  {BPM} BPM  |  {int(mm)}:{ss:04.1f}  |  44.1kHz / 24-bit estéreo")
print(f"   Peak: {peak_db:+.1f} dBFS   RMS: {rms_db:+.1f} dBFS")
print(f"   Reproducir: ffplay {output_file}")
