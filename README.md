```
                          ;,'
                  _o_    ;:;'
              ,-.'---`.__ ;
             ((j`=====',-'
              `-\     /
                 `-=-'

         4 1 8  ·  h y p n o t i c  t e a
```

# 418 - hypnotic tea

Track de **hard groove hipnótico de club** (techno underground)
renderizado por código. Sin IA generativa: todo es síntesis DSP + samples
procesados con numpy/scipy/soundfile.

> 🎧 **Escuchar:** [SoundCloud](https://soundcloud.com/418techno/418-hypnotic-tea)

Este repositorio contiene **solo el código** para generar el tema. El audio
(`418-hypnotic-tea.wav` + 18 stems) es la *salida* de `render.py` y no se
versiona: se regenera en local (ver [Uso](#uso)).

| | |
|---|---|
| **Tempo** | 142 BPM |
| **Largo** | 160 barras (~4:31) |
| **Salida** | `418-hypnotic-tea.wav` — estéreo 24-bit, 44.1 kHz (generado en local) |
| **Stems** | 18 pistas en `stems/` (generadas en local) |
| **Loudness** | peak −0.8 dBFS · RMS ≈ −9.6 dBFS |
| **Licencia** | CC BY-NC 4.0 (ver `LICENSE`) |

## Qué se ha hecho

Una pista monolítica y rodante donde la percusión es protagonista y el único
elemento melódico real es un **acid bass de un solo patrón** que evoluciona
sólo por filtro (no por cambio de notas). Un hook de stabs afinados aporta
identidad en el arranque y el clímax sin pisar al acid en el núcleo. Filosofía
hipnótica: repetición con variación cada 8 compases (capas que aparecen y
desaparecen), transiciones por textura, sin drama EDM.

**Estructura:**

| Sección   | Barras  | Carácter                                                        |
|-----------|---------|----------------------------------------------------------------|
| intro     | 0–31    | movimiento cada 8 compases: groove desde el c.8; el bombo desaparece 16–23 (manda la percusión) y vuelve con crash en 24 |
| groove-in | 32–47   | entran capas (hook, stab, ride)                                 |
| main      | 48–79   | núcleo monolítico, el acid al mando                             |
| pausa     | 80–95   | breakdown atmosférico (~2:15): kick y snare fuera; riser de reverb inversa + filtro del acid + pad/drone llenan el wash |
| rebuild   | 96–111  | el suelo vuelve en el drop (96) y construye hacia el peak       |
| peak      | 112–143 | clímax (filtro del acid abierto al máximo)                     |
| outro     | 144–159 | decae por frases, DJ-friendly                                  |

**Capas (18 stems):** kick 4x4 (rueda casi toda la pista) · sub rodante con
sidechain · rumble · loop de percusión · hats · snare backbeat · rim · shaker ·
acid bass · stab · hook (topline melódico) · ride · pad · drone · vocal chop ·
fx · acc (crashes/toms de acento) · rev (reverb-send compartida).

El arreglo es **por sustracción**: cada capa suena solo donde aporta (ride en
rebuild/peak, stab en main/peak, hook en groove-in/peak) y la percusión se
reparte el espectro (rim = cuerpo, hats = brillo, shaker = aire) para que la
mezcla quede limpia.

## Cómo está hecho

`render.py` es el motor, de arriba a abajo:

1. **Grid** — constantes de tempo/swing y helpers para colocar audio en el
   timeline por step (semicorchea).
2. **Sonidos** — carga samples de `samples/` (kik/hat/percus/snare) y sintetiza
   el resto (sub, acid, stab, hook, ride, pad, vocal, atmósfera).
3. **Secuenciación** — bucle barra a barra que escribe cada hit en el buffer de
   su capa (con humanize de posición/velocidad y variación cada 8 compases).
4. **Buses** — por capa: EQ + saturación + compresión + sidechain al kick +
   reverb/delay. Envolventes de energía (`breakpoint_env`) activan/apagan capas
   según la sección. Una reverb-send compartida da la sala común.
5. **Master** — DJ filter → EQ → glue comp → saturación → mono low end → stereo
   width → push (+7 dB) → soft clip → brickwall (−0.8 dB) → fades → brickwall
   final (−0.7 dB). Export de stems + WAV final.

Motor DSP propio en `engine/` (sin dependencias de audio externas):

- `fx.py` — compresión, sidechain, reverb (plate), saturación, delay ping-pong,
  EQ (low-cut/shelf/peaking/LP), mono low-end, stereo width, soft clip, limiter
  brickwall, fades.
- `atmos.py` — sub boom, swell reverso, rumble, impacto, drone armónico, shaker,
  rim, crash, tom.
- `automation.py` — `breakpoint_env`, `lfo`, `moving_lowpass`/`moving_highpass`
  (filtros con cutoff automatizado), `reverb_space` (con pre-delay/damping),
  humanize de timing/velocidad y RNG sembrado.

El acid se sintetiza inline en `render.py` (saw+tri+sub → SVF resonante con
envolvente de cutoff por nota). En el bus pasa por `moving_lowpass` con una
curva de cutoff que abre lento de groove-in a peak, más un LFO de wobble: por
eso un patrón fijo "evoluciona" sin cambiar de notas.

## Uso

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python render.py
```

Genera `418-hypnotic-tea.wav` y los 18 stems en `stems/`. El render es
determinista (RNG sembrado): misma entrada → mismo WAV.
