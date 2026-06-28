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
(`418-hypnotic-tea.wav` + 15 stems) es la *salida* de `render.py` y no se
versiona: se regenera en local (ver [Uso](#uso)).

| | |
|---|---|
| **Tempo** | 142 BPM |
| **Largo** | 160 barras (~4:31) |
| **Salida** | `418-hypnotic-tea.wav` — estéreo 24-bit, 44.1 kHz (generado en local) |
| **Stems** | 15 pistas en `stems/` (generadas en local) |
| **Loudness** | peak −0.7 dBFS · RMS ≈ −12 dBFS |
| **Licencia** | CC BY-NC 4.0 (ver `LICENSE`) |

## Qué se ha hecho

Una pista monolítica y rodante donde la percusión es protagonista y el único
elemento melódico es un **acid bass de un solo patrón** que evoluciona sólo por
filtro (no por cambio de notas). Filosofía trance/hipnótica: repetición, no
variación. Transiciones casi imperceptibles, sin drama EDM (sin risers/impacts).

**Estructura:**

| Sección   | Barras  | Carácter                          |
|-----------|---------|-----------------------------------|
| intro     | 0–31    | tool-y, DJ-friendly               |
| groove-in | 32–47   | entran capas                      |
| main      | 48–95   | núcleo monolítico                 |
| break     | 96–103  | dip sutil (kick rueda, sin snare) |
| rebuild   | 104–111 | tensión                           |
| peak      | 112–143 | clímax (1 lift sutil)             |
| outro     | 144–159 | drumcéntrico, DJ-friendly         |

**Capas (15 stems):** kick 4x4 (rueda toda la pista) · sub rodante con sidechain
· rumble · loop de percusión · hats · snare backbeat · rim · shaker · acid bass
· stab · ride · pad · drone · vocal chop · fx.

## Cómo está hecho

`render.py` es el motor, de arriba a abajo:

1. **Grid** — constantes de tempo/swing y helpers para colocar audio en el
   timeline por step (semicorchea).
2. **Sonidos** — carga samples de `samples/` (kik/hat/percus/snare) y sintetiza
   el resto (sub, acid, stab, ride, pad, vocal, atmósfera).
3. **Secuenciación** — bucle barra a barra que escribe cada hit en el buffer de
   su capa (con humanize de posición/velocidad).
4. **Buses** — por capa: EQ + saturación + compresión + sidechain al kick +
   reverb/delay. Envolventes de energía (`breakpoint_env`) activan/apagan capas
   según la sección.
5. **Master** — EQ → glue comp → mono low end → stereo width → push → soft clip
   → fades → brickwall a −0.7 dB. Export de stems + WAV final.

Motor DSP propio en `engine/`:

- `fx.py` — compresión, sidechain, reverb, saturación, delay, EQ, limiter
- `synth_engine.py` — síntesis (acid: saw+tri+sub → SVF resonante + cutoff env)
- `atmos.py` — sub boom, swells, rumble, shaker, rim, drones
- `automation.py` — envolventes, LFOs, filtros móviles, humanize

El acid usa un filtro vivo automatizado (`moving_lowpass`) que abre lento de
groove-in a peak, más un LFO de wobble: por eso un patrón fijo "evoluciona".

## Uso

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python render.py
```

Genera `418-hypnotic-tea.wav` y los 15 stems en `stems/`.
