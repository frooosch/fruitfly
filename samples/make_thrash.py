"""Original 20 s thrash-metal track at 212 BPM (the tempo of Metallica's "Master of Puppets"), made for this project.
Only the style and tempo are borrowed: the riff, drums and sound are synthesised here, no recording is used.

    .venv/bin/python samples/make_thrash.py      # -> samples/thrash_212bpm.wav

Structure (1 bar = 4 beats = 1.13 s): 2 bars quiet intro, crash, 8 bars riff, 2 bars stop-time hits, riff to the end.
"""
import wave
from pathlib import Path

import numpy as np

SR, BPM, LEN = 44100, 212, 20.0
BEAT = 60 / BPM
BAR = 4 * BEAT
rng = np.random.default_rng(212)
out = np.zeros(int(SR * LEN))


def put(sig, t):
    i = int(t * SR)
    if i < len(out):
        out[i:i + len(sig)] += sig[:len(out) - i]


def env(n, decay):
    return np.exp(-np.arange(n) / SR / decay)


def guitar(freq, dur, mute=False, gain=1.0):
    """Power chord (root + fifth + octave), two detuned saws each, hard-clipped like an overdriven amp."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = sum(((t * f * d) % 1 * 2 - 1) for f in (freq, freq * 1.5, freq * 2) for d in (0.997, 1.003))
    s = np.tanh(4 * s) * env(n, 0.06 if mute else 0.6)
    if mute:  # palm mute: dull the top end with a one-pole low-pass
        y, a = np.empty_like(s), 0.15
        acc = 0.0
        for i, v in enumerate(s):
            acc += a * (v - acc)
            y[i] = acc
        s = y * 2
    return gain * s * np.minimum(1, np.arange(n) / 40)


def kick():
    n = int(0.15 * SR)
    f = 45 + 75 * env(n, 0.03)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.08) * 1.4


def snare():
    n = int(0.18 * SR)
    return (rng.standard_normal(n) * 0.7 + np.sin(2 * np.pi * 190 * np.arange(n) / SR)) * env(n, 0.05) * 0.9


def hat(n_s=0.04):
    n = int(n_s * SR)
    x = rng.standard_normal(n)
    return np.diff(x, prepend=0) * env(n, 0.012) * 0.25


def crash():
    n = int(1.2 * SR)
    return np.diff(rng.standard_normal(n), prepend=0) * env(n, 0.35) * 0.4


E2 = 82.41
# original riff, one bar of 16th notes: semitones above low E, None = palm-muted chug on E
RIFF = [None, None, 3, None, None, 6, None, 5, None, None, 3, None, 10, 8, 7, 5]


def riff_bar(t0, double_drums=False):
    s16 = BEAT / 4
    for k, note in enumerate(RIFF):
        f = E2 * 2 ** ((note or 0) / 12)
        put(guitar(f, s16 * (0.9 if note is None else 1.6), mute=note is None, gain=0.5 if note is None else 0.4), t0 + k * s16)
    for b in range(4):
        put(kick(), t0 + b * BEAT)
        if double_drums or b % 2 == 0:
            put(kick(), t0 + b * BEAT + BEAT / 2)
        if b % 2 == 1:
            put(snare(), t0 + b * BEAT)
        for h in range(2):
            put(hat(), t0 + b * BEAT + h * BEAT / 2)


# intro: quiet clean E-minor arpeggio
for k in range(16):
    f = E2 * 2 ** ([12, 19, 24, 27, 24, 19, 15, 19][k % 8] / 12)
    n = int(BEAT * SR)
    put(np.sin(2 * np.pi * f * np.arange(n) / SR) * env(n, 0.25) * 0.12, k * BEAT / 2)
t = 2 * BAR
put(crash(), t)
for b in range(8):
    riff_bar(t + b * BAR)
t += 8 * BAR
for b in range(2):  # stop-time: chord + kick + crash on beats 1 and 3, silence between
    for beat in (0, 2):
        tt = t + b * BAR + beat * BEAT
        put(guitar(E2 * 2 ** (5 / 12), BEAT * 1.2, gain=0.45), tt)
        put(kick(), tt)
        put(crash() * 0.6, tt)
t += 2 * BAR
b = 0
while t + b * BAR < LEN:
    riff_bar(t + b * BAR, double_drums=True)
    b += 1
put(crash(), LEN - 0.9)

out = out / np.abs(out).max() * 0.9
pcm = (out * 32767).astype('<i2')
dst = Path(__file__).with_name('thrash_212bpm.wav')
with wave.open(str(dst), 'wb') as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(dst, f'{LEN:.0f} s, {BPM} BPM')
