#!/usr/bin/env python3
"""Generates the music in this library.

Every track is composed and synthesised from scratch by this script with numpy: no samples, loops or recordings from
anywhere else. This script and the audio it makes are dedicated to the public domain (CC0-1.0). Random seeds are fixed,
so a run reproduces the same files.

    python tools/generate_music.py                  # every track, into music/
    python tools/generate_music.py --only phonk     # tracks whose id contains "phonk"
    python tools/generate_music.py --list
    python tools/generate_music.py --ffmpeg /path/to/ffmpeg

Needs Python 3.10+, numpy, and ffmpeg with libmp3lame. Afterwards rebuild library.json from the ReelForge folder:
    npm run library:build -- <path to this repo>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 44100
TAU = 2 * np.pi
TARGET_LUFS = -14.0
CEILING = 10 ** (-2.0 / 20)  # dBTP before encoding
MAX_PEAK = -1.0  # dBTP of the MP3; when encoding adds more than expected, the track is limited harder
ROOT = Path(__file__).resolve().parent.parent
SOURCE = 'https://github.com/Tekush1/public/blob/main/tools/generate_music.py'


# ---------------------------------------------------------------------------------------------------------- basics


def ns(sec):
    """Seconds to samples."""
    return max(0, int(round(sec * SR)))


def tt(n):
    return np.arange(n) / SR


def norm(x):
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def edge(x, fade_in=0.001, fade_out=0.005):
    """Short fades at both ends so a sound never clicks."""
    n = x.shape[-1]
    a, b = min(n, ns(fade_in)), min(n, ns(fade_out))
    if a > 1:
        x[..., :a] *= np.linspace(0.0, 1.0, a)
    if b > 1:
        x[..., n - b :] *= np.linspace(1.0, 0.0, b)
    return x


_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_ACC = {'': 0, '#': 1, 'b': -1}
_QUALITY = {
    '': [0, 4, 7],
    'm': [0, 3, 7],
    'sus2': [0, 2, 7],
    'sus4': [0, 5, 7],
    '7': [0, 4, 7, 10],
    'maj7': [0, 4, 7, 11],
    'm7': [0, 3, 7, 10],
    'maj9': [0, 4, 7, 11, 14],
    'm9': [0, 3, 7, 10, 14],
    '13': [0, 4, 10, 14, 21],
    'maj7#11': [0, 4, 7, 11, 18],
}


def midi(note):
    """'C4' -> 60, 'F#3' -> 54, 'Bb2' -> 46; numbers pass through."""
    if not isinstance(note, str):
        return int(note)
    m = re.fullmatch(r'([A-G])([#b]?)(-?\d)', note)
    if not m:
        raise ValueError(f'bad note {note!r}')
    return 12 * (int(m.group(3)) + 1) + _PC[m.group(1)] + _ACC[m.group(2)]


def hz(note):
    return 440.0 * 2 ** ((midi(note) - 69) / 12)


def _split(name):
    m = re.fullmatch(r'([A-G][#b]?)(.*)', name)
    if not m or m.group(2) not in _QUALITY:
        raise ValueError(f'bad chord {name!r}')
    return (_PC[m.group(1)[0]] + _ACC[m.group(1)[1:]]) % 12, _QUALITY[m.group(2)]


def chord(name, center=60, rootless=False):
    """MIDI notes of a chord. Plain chords are voiced close around `center`, so changes move smoothly; extended ones
    are voiced open, stacked on the root, in the octave that puts them nearest `center`."""
    root, ivs = _split(name)
    if rootless and len(ivs) > 3:
        ivs = [i for i in ivs if i % 12]
    if len(ivs) <= 4 and max(ivs) < 12:
        lo = center - 6
        return sorted(lo + (root + i - lo) % 12 for i in ivs)
    mid = sum(ivs) / len(ivs)
    base = min(range(root, 128, 12), key=lambda b: abs(b + mid - center))
    return [base + i for i in ivs]


def root_note(name, lo=40.0):
    """The chord's root as the MIDI note whose frequency is in [lo, 2*lo)."""
    k = _split(name)[0]
    while hz(k) < lo:
        k += 12
    return k


def third(name):
    return 3 if 3 in _split(name)[1] else 4


def phrase(text):
    """Melody from text: 'A4 0 1.5, C5 1.5 .5 | E5 0 1' is (note, beat, length in beats) per note, '|' between bars.
    Returns [(bar, beat, beats, note)]."""
    events = []
    for bar, chunk in enumerate(text.split('|')):
        for ev in filter(None, (e.strip() for e in chunk.split(','))):
            note, beat, length = ev.split()
            events.append((bar, float(beat), float(length), note))
    return events


def shift(events, bars):
    return [(b + bars, beat, length, note) for b, beat, length, note in events]


# ----------------------------------------------------------------------------------------------------- oscillators


def _phase(freq, n):
    """Phase in cycles for a constant or a per-sample frequency."""
    if np.ndim(freq) == 0:
        return np.arange(n) * (float(freq) / SR)
    return np.cumsum(freq) / SR


def _blep(p, dt):
    """PolyBLEP correction, which removes most of the aliasing of a naive sawtooth."""
    out = np.zeros_like(p)
    lo, hi = p < dt, p > 1 - dt
    d_lo, d_hi = (dt[lo], dt[hi]) if np.ndim(dt) else (dt, dt)
    x = p[lo] / d_lo
    out[lo] = 2 * x - x * x - 1
    x = (p[hi] - 1) / d_hi
    out[hi] = x * x + 2 * x + 1
    return out


def saw(freq, n, phase0=0.0):
    p = (_phase(freq, n) + phase0) % 1.0
    return 2 * p - 1 - _blep(p, np.asarray(freq, dtype=float) / SR)


def pulse(freq, n, width=0.5, phase0=0.0):
    ph = _phase(freq, n) + phase0
    dt = np.asarray(freq, dtype=float) / SR
    a, b = ph % 1.0, (ph + width) % 1.0
    return (2 * a - 1 - _blep(a, dt)) - (2 * b - 1 - _blep(b, dt))


def sine(freq, n, phase0=0.0):
    return np.sin(TAU * (_phase(freq, n) + phase0))


def tri(freq, n, phase0=0.0):
    return 4 * np.abs((_phase(freq, n) + phase0) % 1.0 - 0.5) - 1


def adsr(dur, a=0.005, d=0.1, s=0.8, r=0.1):
    """Envelope of a note held for `dur` seconds, then released over `r` seconds."""
    n_on, n_r = max(2, ns(dur)), max(2, ns(r))
    t = tt(n_on)
    a = max(a, 1e-4)
    on = np.where(t < a, t / a, s + (1 - s) * np.exp(-3 * (t - a) / max(d, 1e-4)))
    return np.concatenate([on, on[-1] * (1 - np.arange(n_r) / n_r) ** 3])


# --------------------------------------------------------------------------------------------------------- effects


def _response(f, kind, fc, order=2, q=None, fc2=None):
    f = np.maximum(f, 1e-3)
    if kind in ('lp', 'hp'):
        w = f / fc if kind == 'lp' else fc / f
        if q:
            return 1 / np.sqrt((1 - w * w) ** 2 + (w / q) ** 2)
        return 1 / np.sqrt(1 + w ** (2 * order))
    if kind == 'bp':
        return _response(f, 'hp', fc, order) * _response(f, 'lp', fc2, order)
    raise ValueError(kind)


def filt(x, kind, fc, order=2, q=None, fc2=None):
    """Zero-phase filter: 'lp', 'hp', or 'bp' (fc to fc2); `q` makes lp/hp resonant."""
    n = x.shape[-1]
    if n == 0:
        return x
    size = 1 << int(np.ceil(np.log2(n + SR // 5)))
    h = _response(np.fft.rfftfreq(size, 1 / SR), kind, fc, order, q, fc2)
    return np.fft.irfft(np.fft.rfft(x, size) * h, size)[..., :n]


def sweep(x, kind, cutoff, q=None, order=2, size=4096, hop=1024):
    """Filter whose cutoff moves: cutoff(seconds from the start of x) -> Hz."""
    n = x.shape[-1]
    win = np.sqrt(np.hanning(size + 1)[:-1])
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(size, 2 * size)])
    out = np.zeros_like(xp)
    weight = np.zeros(xp.shape[-1])
    freqs = np.fft.rfftfreq(size, 1 / SR)
    for start in range(0, xp.shape[-1] - size + 1, hop):
        h = _response(freqs, kind, float(cutoff(max((start - size / 2) / SR, 0.0))), order, q)
        out[..., start : start + size] += np.fft.irfft(np.fft.rfft(xp[..., start : start + size] * win) * h, size) * win
        weight[start : start + size] += win * win
    return out[..., size : size + n] / np.maximum(weight[size : size + n], 1e-9)


def reverb(x, seconds=2.0, predelay=0.012, bright=0.5, seed=7):
    """Wet signal of a stereo reverb: convolution with decaying noise whose high end dies away faster."""
    rng = np.random.default_rng(seed)
    m = ns(seconds)
    t = tt(m)
    noise = rng.standard_normal((2, m))
    low = filt(noise, 'lp', 2500, 1)
    tau = seconds / 6.9
    ir = low * np.exp(-t / tau) + (noise - low) * np.exp(-t / (tau * (0.3 + 0.5 * bright)))
    ir[:, : ns(0.008)] *= np.linspace(0, 1, ns(0.008))
    ir = np.pad(ir, ((0, 0), (ns(predelay), 0)))
    ir /= np.sqrt(np.sum(ir**2, axis=1, keepdims=True))
    xs = x if x.ndim == 2 else np.vstack([x, x])
    n = xs.shape[1]
    size = 1 << int(np.ceil(np.log2(n + ir.shape[1])))
    return np.fft.irfft(np.fft.rfft(xs, size) * np.fft.rfft(ir, size), size)[:, :n]


def echo(x, delay, feedback=0.35, taps=6, tone=4000.0):
    """Ping-pong echoes (wet only)."""
    xs = x if x.ndim == 2 else np.vstack([x, x])
    n, d = xs.shape[1], ns(delay)
    out = np.zeros_like(xs)
    for k in range(1, taps + 1):
        if d * k >= n:
            break
        src = xs[::-1] if k % 2 else xs
        out[:, d * k :] += feedback**k * src[:, : n - d * k]
    return filt(out, 'lp', tone, 1)


def duck(n, hits, depth=0.6, release=0.2):
    """Gain curve that dips at every hit and recovers (sidechain pumping)."""
    env = np.ones(n)
    m = ns(release * 2)
    shape = 1 - depth * np.exp(-tt(m) / (release / 3))
    a = ns(0.004)
    shape[:a] = 1 - depth * np.linspace(0, 1, a)
    for h in hits:
        s = ns(h)
        if s < n:
            e = min(n, s + m)
            env[s:e] = np.minimum(env[s:e], shape[: e - s])
    return env


def drive(x, amount=2.0):
    return np.tanh(amount * x) / np.tanh(amount)


def pan(x, p=0.0):
    a = (p + 1) * np.pi / 4
    return np.vstack([x * np.cos(a), x * np.sin(a)]) * np.sqrt(2)


def _running_min(a, w):
    """Minimum over a centred window of w (odd) samples, in O(n) (van Herk / Gil-Werman)."""
    if w <= 1:
        return a.copy()
    h = w // 2
    p = np.concatenate([np.ones(h), a, np.ones(w)])
    blocks = -(-len(p) // w)
    p = np.concatenate([p, np.ones(blocks * w - len(p))]).reshape(blocks, w)
    pre = np.minimum.accumulate(p, axis=1).ravel()
    suf = np.minimum.accumulate(p[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.minimum(suf[: len(a)], pre[w - 1 : w - 1 + len(a)])


def _moving_avg(a, w):
    """Mean over a centred window of w (odd) samples."""
    if w <= 1:
        return a
    h = w // 2
    c = np.cumsum(np.concatenate([[0.0], np.full(h, a[0]), a, np.full(h, a[-1])]))
    return (c[w:] - c[:-w]) / w


def truepeak(x, factor=4, block=1 << 16, pad=512):
    """Per-sample peak over the channels of the band-limited waveform, including the points between samples
    (`factor`x oversampled, as a true-peak meter or a DAC sees it). Computed in overlapping blocks."""
    x = np.atleast_2d(x)
    n = x.shape[-1]
    xp = np.pad(x, ((0, 0), (pad, pad)))  # silence around the signal, so every block has a margin on both sides
    out = np.empty(n)
    for s in range(0, n, block):
        e = min(n, s + block)
        seg = xp[:, s : e + 2 * pad]
        m = seg.shape[-1]
        up = np.zeros((x.shape[0], factor * m // 2 + 1), complex)
        spec = np.fft.rfft(seg)
        up[:, : spec.shape[1]] = spec
        wave = np.abs(np.fft.irfft(up, factor * m) * factor).max(axis=0).reshape(m, factor).max(axis=1)
        out[s:e] = wave[pad : pad + e - s]
    return out


def limiter(x, ceiling=CEILING, ramp=0.04):
    """Look-ahead true-peak limiter. Around every peak above `ceiling` the gain ramps down over `ramp` seconds, is
    exactly low enough at the peak, and ramps back up: no clicks, and the peak never passes the ceiling."""
    need = np.minimum(1.0, ceiling / np.maximum(truepeak(x), 1e-9))
    w = 2 * ns(ramp / 2) + 1
    gain = _moving_avg(_running_min(need, w), w)
    return np.clip(x * gain, -ceiling, ceiling)


# ------------------------------------------------------------------------------------------------------ percussion


def kick(rng, tone=52.0, punch=3.0, decay=0.3, click=0.4, amount=1.5):
    n = ns(decay * 1.8)
    t = tt(n)
    f = tone * (1 + (punch - 1) * np.exp(-t / 0.03))
    body = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-np.maximum(t - 0.008, 0) / (decay / 3))
    snap = filt(rng.standard_normal(n) * np.exp(-t / 0.003), 'hp', 1800, 1) * click
    return edge(drive(body + snap, amount), 0.0005, 0.01)


def snare(rng, tone=190.0, decay=0.16, snap=0.9, body=0.5):
    n = ns(decay * 2.5)
    t = tt(n)
    ph = TAU * np.cumsum(tone * (1 + 0.4 * np.exp(-t / 0.012))) / SR
    shell = (np.sin(ph) + 0.45 * np.sin(1.62 * ph)) * np.exp(-t / 0.05)
    wires = filt(rng.standard_normal(n), 'bp', 1500, 2, fc2=9000) * np.exp(-t / (decay / 2.5))
    return edge(drive(body * shell + snap * wires, 1.3))


def clap(rng, decay=0.12):
    n = ns(0.05 + decay * 3)
    t = tt(n)
    env = np.zeros(n)
    for k, t0 in enumerate((0.0, 0.010, 0.021, 0.033)):
        s = ns(t0)
        tail = decay / 2.2 if k == 3 else 0.0045
        env[s:] = np.maximum(env[s:], (1.0 if k == 3 else 0.75) * np.exp(-(t[s:] - t0) / tail))
    return edge(filt(rng.standard_normal(n), 'bp', 900, 2, fc2=6000) * env)


_HAT = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


def hat(rng, open_=False, decay=None, tone=1.0):
    d = decay or (0.25 if open_ else 0.04)
    n = ns(d * 4 + 0.01)
    t = tt(n)
    metal = sum(np.sign(np.sin(TAU * f * tone * t + rng.uniform(0, TAU))) for f in _HAT)
    x = filt(0.25 * metal + 0.6 * rng.standard_normal(n), 'bp', 7000, 2, fc2=15000)
    return edge(x * np.exp(-t / (d / 2.3)))


def shaker(rng, decay=0.06):
    n = ns(decay * 4)
    t = tt(n)
    env = (1 - np.exp(-t / 0.008)) * np.exp(-t / (decay / 2))
    return edge(filt(rng.standard_normal(n), 'bp', 4500, 2, fc2=12000) * env)


def rim(rng):
    n = ns(0.08)
    t = tt(n)
    x = (np.sin(TAU * 820 * t) + 0.5 * np.sin(TAU * 1650 * t)) * np.exp(-t / 0.012)
    return edge(x + filt(rng.standard_normal(n), 'hp', 3000, 1) * np.exp(-t / 0.004) * 0.5)


def tom(rng, freq=110.0, decay=0.4):
    n = ns(decay * 2.5)
    t = tt(n)
    x = np.sin(TAU * np.cumsum(freq * (1 + 0.6 * np.exp(-t / 0.04))) / SR) * np.exp(-t / (decay / 3))
    x += filt(rng.standard_normal(n), 'bp', 300, 2, fc2=3000) * np.exp(-t / 0.02) * 0.25
    return edge(drive(x, 1.4))


def taiko(rng, freq=62.0):
    n = ns(1.6)
    t = tt(n)
    ph = TAU * np.cumsum(freq * (1 + 0.35 * np.exp(-t / 0.05))) / SR
    x = np.sin(ph) * np.exp(-t / 0.35) + 0.5 * np.sin(2.3 * ph) * np.exp(-t / 0.12)
    x += filt(rng.standard_normal(n), 'lp', 1200) * np.exp(-t / 0.03) * 0.6
    return edge(drive(x, 1.5))


def cowbell(freq=540.0, decay=0.18):
    n = ns(decay * 3)
    t = tt(n)
    x = filt(pulse(freq, n) + pulse(freq * 1.4815, n), 'bp', freq * 0.9, 2, fc2=freq * 6)
    return edge(x * (0.65 * np.exp(-t / 0.012) + 0.35 * np.exp(-t / (decay / 2))))


def gated_snare(rng):
    """80s snare: a big reverb that is cut off short."""
    dry = np.zeros(ns(0.45))
    hit = snare(rng, 200, 0.18, 1.0, 0.6)
    dry[: len(hit)] = hit[: len(dry)]
    wet = norm(reverb(dry, 1.8, seed=int(rng.integers(1 << 30))).mean(axis=0))
    gate = np.ones(len(dry))
    g = ns(0.26)
    gate[g:] = np.linspace(1, 0, len(dry) - g) ** 4
    return edge(dry + 0.8 * wet * gate)


def dhol_bass(rng):
    n = ns(0.6)
    t = tt(n)
    ph = TAU * np.cumsum(68 * (1 + 0.5 * np.exp(-t / 0.03))) / SR
    x = np.sin(ph) * np.exp(-t / 0.18) + 0.3 * np.sin(2.1 * ph) * np.exp(-t / 0.06)
    x += filt(rng.standard_normal(n), 'bp', 150, 2, fc2=1500) * np.exp(-t / 0.015) * 0.5
    return edge(drive(x, 1.6))


def dhol_stick(rng):
    n = ns(0.2)
    t = tt(n)
    x = (np.sin(TAU * 410 * t) + 0.6 * np.sin(TAU * 984 * t)) * np.exp(-t / 0.045)
    return edge(x + filt(rng.standard_normal(n), 'hp', 2500) * np.exp(-t / 0.008) * 0.7)


def tabla(rng, bol, sa=277.18):
    """A tabla stroke ('dha', 'ge', 'na', 'ti', 'ka', 'dhi', 'tun'): treble drum tuned to Sa, bass drum, or both."""
    right = {'dha': 'na', 'dhi': 'tin', 'na': 'na', 'ta': 'na', 'tin': 'tin', 'ti': 'ti', 'tun': 'tun'}.get(bol)
    left = {'dha': 'ge', 'dhi': 'ge', 'ge': 'ge', 'ka': 'ke', 'ke': 'ke'}.get(bol)
    n = ns(0.9)
    t = tt(n)
    x = np.zeros(n)
    if right:
        decay = {'na': 0.35, 'tin': 0.12, 'ti': 0.04, 'tun': 0.8}[right]
        amps = (1, 0.2, 0.08, 0.04, 0.02) if right == 'tun' else (1, 0.5, 0.33, 0.2, 0.12)
        for k, a in enumerate(amps, 1):
            x += a * np.sin(TAU * sa * k * t + rng.uniform(0, TAU)) * np.exp(-t * np.sqrt(k) / decay)
        x += filt(rng.standard_normal(n), 'hp', 2000) * np.exp(-t / 0.004) * 0.4
    if left == 'ge':  # the pitch rises as the palm presses the bass drum
        x += 1.1 * np.sin(TAU * np.cumsum(95 * (1 + 0.18 * (1 - np.exp(-t / 0.08)))) / SR) * np.exp(-t / 0.28)
    elif left == 'ke':
        x += filt(rng.standard_normal(n), 'lp', 600) * np.exp(-t / 0.02) * 0.9
    return edge(x)


# ------------------------------------------------------------------------------------------------------- effects fx


def crash(rng, decay=1.6):
    n = ns(decay * 1.5)
    t = tt(n)
    return edge(filt(rng.standard_normal(n), 'bp', 3500, 2, fc2=15000) * np.exp(-t / (decay / 3)), 0.001, 0.05)


def reverse_crash(rng, dur):
    return edge(crash(rng, dur)[: ns(dur)][::-1].copy(), 0.02, 0.003)


def riser(rng, dur, lo=300.0, hi=9000.0):
    n = ns(dur)
    y = sweep(rng.standard_normal(n), 'lp', lambda sec: lo * (hi / lo) ** min(1.0, sec / dur), q=2.0)
    return edge(y * np.linspace(0, 1, n) ** 2, 0.01, 0.01)


def uplifter(dur, lo=200.0, hi=1600.0):
    n = ns(dur)
    t = tt(n)
    f = lo * (hi / lo) ** (t / dur)
    return edge(filt(saw(f, n) + saw(f * 1.01, n), 'lp', 5000) * (t / dur) ** 1.5, 0.01, 0.01)


def impact(rng, decay=1.6):
    n = ns(decay * 1.3)
    t = tt(n)
    boom = np.sin(TAU * np.cumsum(48 * (1 + 1.2 * np.exp(-t / 0.05))) / SR) * np.exp(-t / (decay / 3))
    crack = filt(rng.standard_normal(n), 'lp', 4000, 1) * np.exp(-t / 0.06) * 0.6
    return edge(drive(boom + crack, 1.8))


def vinyl(rng, n, density=6.0, hiss=0.015):
    x = np.zeros(n)
    k = rng.poisson(density * n / SR)
    x[rng.integers(0, n, k)] = rng.uniform(-1, 1, k) * rng.uniform(0.1, 1.0, k) ** 2
    return filt(x, 'bp', 1000, 1, fc2=8000) + filt(rng.standard_normal(n), 'bp', 500, 1, fc2=6000) * hiss


def temple_bell(rng, freq=1180.0, decay=3.5):
    n = ns(decay * 1.2)
    t = tt(n)
    x = np.zeros(n)
    for ratio, amp in ((0.5, 0.25), (1.0, 1.0), (2.32, 0.6), (2.98, 0.45), (4.07, 0.3), (5.21, 0.2)):
        wobble = 1 + 0.3 * np.sin(TAU * (2.5 + ratio) * t)
        x += amp * np.sin(TAU * freq * ratio * t + rng.uniform(0, TAU)) * np.exp(-t * (1 + ratio) / (2 * decay)) * wobble
    return edge(x + filt(rng.standard_normal(n), 'hp', 3000, 1) * np.exp(-t / 0.004) * 0.3)


# ----------------------------------------------------------------------------------------------- tonal instruments


def bass_sub(freq, dur, amount=1.2):
    env = adsr(dur, 0.006, 0.25, 0.85, 0.06)
    n = len(env)
    return drive((sine(freq, n) + 0.2 * tri(freq * 2, n)) * env, amount)


def bass_808(freq, dur, slide_from=None, amount=2.2):
    n = ns(dur + 0.03)
    t = tt(n)
    if slide_from:
        f = freq + (slide_from - freq) * np.exp(-t / 0.05)
    else:
        f = freq * (1 + 0.35 * np.exp(-t / 0.015))
    x = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / max(dur * 0.9, 0.2))
    return edge(drive(x, amount), 0.001, 0.03)


def bass_pluck(freq, dur, rng, bright=1800.0, tau=0.09):
    env = adsr(dur, 0.003, 0.2, 0.7, 0.06)
    n = len(env)
    x = saw(freq, n, rng.random())
    dark = filt(x, 'lp', 250)
    x = dark + (filt(x, 'lp', bright) - dark) * np.exp(-tt(n) / tau)
    return drive((0.55 * x + 0.8 * sine(freq, n)) * env, 1.4)


def reese(freq, dur, rng):
    env = adsr(dur, 0.01, 0.3, 0.9, 0.08)
    n = len(env)
    x = saw(freq * 2 ** (12 / 1200), n, rng.random()) + saw(freq * 2 ** (-12 / 1200), n, rng.random())
    return drive((0.5 * filt(x, 'lp', 650, q=1.3) + 0.7 * sine(freq, n)) * env, 1.5)


def epiano(freq, dur, vel=0.7):
    n = ns(dur + 0.35)
    t = tt(n)
    index = (0.6 + 1.6 * vel) * np.exp(-t / 0.35)
    x = np.sin(TAU * freq * t + index * np.sin(TAU * freq * t))
    if freq * 15.7 < 18000:  # the tine's metallic ping
        x += 0.12 * vel * np.sin(TAU * freq * 15.7 * t) * np.exp(-t / 0.03)
    x *= np.exp(-t / 1.6) * (1 + 0.12 * np.sin(TAU * 4.5 * t))
    off = ns(dur)
    x[off:] *= (1 - np.linspace(0, 1, n - off)) ** 2
    return edge(x * vel)


def piano(freq, dur, vel=0.7, rng=None):
    rel = 0.25
    n = ns(dur + rel)
    t = tt(n)
    x = np.zeros(n)
    ring = 3.5 * (220.0 / freq) ** 0.5
    for k in range(1, int(min(12, 15000 / freq)) + 1):
        fk = freq * k * np.sqrt(1 + 0.00035 * k * k)
        amp = 1.0 / k ** (1.3 - 0.5 * vel)
        tau = ring / (1 + 0.45 * (k - 1))
        env = 0.55 * np.exp(-t / (tau * 0.18)) + 0.45 * np.exp(-t / tau)
        x += amp * np.sin(TAU * fk * t + rng.uniform(0, TAU)) * env
        if k <= 3:  # a second, slightly detuned string on the low partials
            x += 0.6 * amp * np.sin(TAU * fk * 1.0007 * t + rng.uniform(0, TAU)) * env
    x += filt(rng.standard_normal(n), 'bp', 800, 2, fc2=5000) * np.exp(-t / 0.006) * 0.15 * vel
    off = ns(dur)
    x[off:] *= np.exp(-(t[off:] - dur) / (rel / 4))
    return edge(x * vel * 0.4)


def pluck(freq, dur, rng, bright=0.7, decay=0.9):
    n = ns(dur + 0.3)
    t = tt(n)
    x = np.zeros(n)
    for k in range(1, int(min(24, 14000 / freq)) + 1):
        tau = decay / (1 + 0.25 * k * k * (1.2 - bright))
        x += np.sin(TAU * k * freq * t + rng.uniform(0, TAU)) * np.exp(-t / tau) / k ** (1.6 - 0.6 * bright)
    off = ns(dur)
    x[off:] *= np.exp(-(t[off:] - dur) / 0.06)
    return edge(x * 0.5, 0.0015)


def bell(freq, dur, ratio=3.5, index=2.0, decay=1.2):
    n = ns(max(dur, decay * 1.5))
    t = tt(n)
    x = np.sin(TAU * freq * t + index * np.exp(-t / (decay * 0.4)) * np.sin(TAU * freq * ratio * t))
    return edge(x * np.exp(-t / (decay / 2.5)))


def synth_pluck(freq, dur, rng, wave='saw', bright=3000.0, dark=600.0, tau=0.1, width=0.5):
    env = adsr(dur, 0.002, 0.18, 0.25, 0.08)
    n = len(env)
    x = saw(freq, n, rng.random()) if wave == 'saw' else pulse(freq, n, width, rng.random())
    lo = filt(x, 'lp', dark)
    return (lo + (filt(x, 'lp', bright) - lo) * np.exp(-tt(n) / tau)) * env


def stack(freqs, dur, rng, voices=3, detune=10.0, attack=0.3, decay=0.5, sustain=0.85, release=0.8, cutoff=2500.0,
          width=0.7, vibrato=0.0, wave='saw'):
    """Detuned oscillators, spread in stereo: pads, strings, supersaws and chord stabs."""
    env = adsr(dur, attack, decay, sustain, release)
    n = len(env)
    t = tt(n)
    out = np.zeros((2, n))
    for f in freqs:
        for v in range(voices):
            pos = v / (voices - 1) * 2 - 1 if voices > 1 else 0.0
            ff = f * 2 ** (pos * detune / 1200)
            if vibrato:
                ff = ff * (1 + vibrato * np.sin(TAU * (4.8 + 0.6 * rng.random()) * t + rng.uniform(0, TAU)))
            osc = saw(ff, n, rng.random()) if wave == 'saw' else pulse(ff, n, 0.5, rng.random())
            a = (pos * width + 1) * np.pi / 4
            out[0] += osc * np.cos(a)
            out[1] += osc * np.sin(a)
    out *= np.sqrt(2 / (len(freqs) * voices))
    if cutoff:
        out = filt(out, 'lp', cutoff)
    return out * env


def brass(freq, dur, rng, attack=0.08):
    env = adsr(dur, attack, 0.3, 0.8, 0.3)
    n = len(env)
    t = tt(n)
    x = saw(freq, n, rng.random()) + 0.7 * saw(freq * 1.003, n, rng.random())
    dark = filt(x, 'lp', 700)
    shape = (1 - np.exp(-t / max(attack, 0.02))) * (0.55 + 0.45 * np.exp(-t / 0.4))
    return (dark + (filt(x, 'lp', 3500) - dark) * shape) * env


def braam(freqs, dur, rng):
    return drive(norm(sum(brass(f, dur, rng, attack=0.25) for f in freqs)), 2.0)


def spiccato(freq, dur, rng):
    env = adsr(dur, 0.01, 0.08, 0.3, 0.08)
    n = len(env)
    return filt(saw(freq, n, rng.random()) + saw(freq * 1.004, n, rng.random()), 'lp', 3200) * env


def harmonium(freqs, dur, rng, attack=0.06):
    env = adsr(dur, attack, 0.2, 0.9, 0.2)
    n = len(env)
    x = sum(pulse(f * (1 + det), n, 0.3, rng.random()) for f in freqs for det in (0.0, 0.0022))
    x = filt(x, 'lp', 2400) * (1 + 0.05 * np.sin(TAU * 5.5 * tt(n)))
    return x * env / np.sqrt(2 * len(freqs))


def tanpura(freq, dur, rng):
    """One tanpura pluck: harmonics that bloom one after another, which is the instrument's buzzing shimmer."""
    n = ns(dur)
    t = tt(n)
    x = np.zeros(n)
    for k in range(1, 40):
        if freq * k > 11000:
            break
        bloom = np.exp(-(((t - (0.15 + 0.045 * k)) / (0.25 + 0.03 * k)) ** 2))
        amp = np.exp(-t / 2.4) * (0.35 + (0.9 if k > 3 else 0.2) * bloom) / k**0.85
        x += amp * np.sin(TAU * freq * k * (1 + 0.0003 * rng.standard_normal()) * t + rng.uniform(0, TAU))
    return edge(x, 0.004, 0.3)


def legato(song, events, glide=0.05, vibrato=0.006, rate=5.2, attack=0.04):
    """Frequency and loudness curves, as long as the song, for a single melodic line that glides between notes."""
    n = song.n
    logf = np.full(n, np.nan)
    amp = np.zeros(n)
    gap = ns(0.03)
    for bar, beat, length, note in events:
        s0 = ns(song.t(bar, beat))
        s1 = min(n, s0 + ns(length * song.beat))
        logf[s0:s1] = np.log2(hz(note))
        amp[s0 : max(s0 + 1, s1 - gap)] = 1.0
    known = ~np.isnan(logf)
    idx = np.where(known, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    idx[: int(np.argmax(known))] = int(np.argmax(known))
    logf = _moving_avg(logf[idx], 2 * ns(glide) + 1)
    depth = vibrato * _moving_avg(amp, 2 * ns(0.35) + 1)  # vibrato grows on held notes
    freq = 2 ** (logf + depth * np.sin(TAU * rate * tt(n)))
    h = ns(attack)
    amp = _moving_avg(amp, 2 * h + 1)
    return freq, np.concatenate([np.zeros(h), amp[: n - h]])


def flute(freq, amp, rng):
    ph = np.cumsum(freq) / SR
    x = np.sin(TAU * ph) + 0.18 * np.sin(2 * TAU * ph + 0.7) + 0.05 * np.sin(3 * TAU * ph + 1.3)
    return (x + filt(rng.standard_normal(len(freq)), 'bp', 1500, 1, fc2=7000) * 0.06) * amp


def whistle(freq, amp, rng):
    ph = np.cumsum(freq) / SR
    air = filt(rng.standard_normal(len(freq)), 'bp', 2000, 1, fc2=8000) * 0.03
    return (np.sin(TAU * ph) + 0.08 * np.sin(2 * TAU * ph) + air) * amp


def lead_saw(freq, amp, rng):
    n = len(freq)
    return filt(saw(freq, n, rng.random()) + saw(freq * 1.004, n, rng.random()), 'lp', 4500) * amp * 0.5


# ------------------------------------------------------------------------------------------------- song structure

VELOCITY = {'X': 1.0, 'x': 0.78, 'o': 0.42, 'r': 0.6, 't': 0.6}


class Kit:
    """A few variations of each drum sound, used in turn so repeated hits are not identical."""

    def __init__(self, rng, variants=4, **sounds):
        self.sounds = {k: [norm(fn(rng)) for _ in range(variants)] for k, fn in sounds.items()}
        self.used = dict.fromkeys(sounds, 0)

    def __call__(self, name):
        self.used[name] += 1
        options = self.sounds[name]
        return options[self.used[name] % len(options)]


class Song:
    """A song in 4/4: named stereo buses that sounds are placed on, mixed at the end."""

    def __init__(self, bpm, bars, seed, tail=3.0):
        self.bpm, self.bars = bpm, bars
        self.beat = 60.0 / bpm
        self.bar = 4 * self.beat
        self.n = ns(bars * self.bar + tail)
        self.rng = np.random.default_rng(seed)
        self.buses = {}
        self.times = {}

    def t(self, bar, beat=0.0):
        return (4 * bar + beat) * self.beat

    def put(self, bus, sig, at, p=0.0, gain=1.0):
        if sig.ndim == 1:
            sig = pan(sig, p)
        s = ns(at)
        if s >= self.n or gain == 0:
            return
        e = min(self.n, s + sig.shape[1])
        target = self.buses.setdefault(bus, np.zeros((2, self.n), dtype=np.float32))
        target[:, s:e] += gain * sig[:, : e - s]
        self.times.setdefault(bus, []).append(at)

    def hits(self, pattern, bar, swing=0.0, unit=1):
        """(time, velocity) of each hit in a one-bar step pattern, of any length (16 = sixteenths, 12 = triplets).
        'X' accent, 'x' hit, 'o' ghost, 'r' two quick hits, 't' three quick hits, '.' rest."""
        steps = pattern.replace(' ', '')
        step = self.bar / len(steps)
        out = []
        for i, c in enumerate(steps):
            if c == '.':
                continue
            at = self.t(bar) + i * step + (swing * unit * step if swing and i % (2 * unit) == unit else 0.0)
            if c in 'rt':
                k = 2 if c == 'r' else 3
                out += [(at + j * step / k, VELOCITY[c] * (0.8 + 0.2 * j / k)) for j in range(k)]
            else:
                out.append((at, VELOCITY[c]))
        return out

    def drum(self, bus, kit, name, pattern, bars, gain=1.0, p=0.0, swing=0.0, unit=1, human=0.003):
        for bar in bars:
            pat = pattern(bar) if callable(pattern) else pattern
            for at, vel in self.hits(pat, bar, swing, unit) if pat else ():
                jitter = self.rng.normal(0, human) if human else 0.0
                self.put(bus, kit(name), max(0.0, at + jitter), p=p, gain=vel * gain)

    def notes(self, bus, events, fn, bar0=0, gain=1.0, p=0.0, human=0.004):
        for bar, beat, length, note in events:
            at = self.t(bar0 + bar, beat) + (self.rng.normal(0, human) if human else 0.0)
            self.put(bus, fn(hz(note), length * self.beat), max(0.0, at), p=p, gain=gain)

    def fx(self, bus, fn):
        if bus in self.buses:
            self.buses[bus] = fn(self.buses[bus].astype(np.float64)).astype(np.float32)


def active_rms(x, frame=2048):
    """RMS over the parts of a bus where it actually plays."""
    p = np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=0)
    k = len(p) // frame
    frames = p[: k * frame].reshape(k, frame).mean(axis=1)
    if not k or frames.max() <= 0:
        return 0.0
    return float(np.sqrt(frames[frames > frames.max() * 1e-3].mean()))


def mix(song, levels):
    """Sum the buses, each scaled so that its level while it plays is levels[bus] dB (RMS)."""
    missing = set(song.buses) - set(levels)
    if missing:
        raise ValueError(f'no level for {sorted(missing)}')
    out = np.zeros((2, song.n))
    for bus, db in levels.items():
        r = active_rms(song.buses[bus]) if bus in song.buses else 0.0
        if r > 0:
            out += song.buses[bus] * (10 ** (db / 20) / r)
    return out


def at_steps(song, bar, steps, sub=16):
    return [song.t(bar) + i * song.bar / sub for i in steps]


# ------------------------------------------------------------------------------------------------------------ tracks


def t_lofi():
    s = Song(85, 24, seed=11)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 54, 2.4, 0.3, 0.2, 1.3), snare=lambda g: snare(g, 210, 0.13, 0.55, 0.7),
              hat=lambda g: hat(g, decay=0.028), rim=rim)
    prog = ['Dm9', 'G13', 'Cmaj9', 'Am9']
    groove = range(4, 22)
    for bar in range(24):
        name = prog[bar % 4]
        for i, m in enumerate(chord(name, 60, rootless=True)):
            at = s.t(bar) + 0.02 * i + r.normal(0, 0.004)
            s.put('keys', epiano(hz(m), s.beat * 3.75, 0.45 + 0.15 * r.random()), at, p=-0.3 + 0.2 * i)
        if bar in groove:
            root = root_note(name, 55)
            for beat, length, step in ((0, 1.6, 0), (2.5, 0.45, 0), (3, 0.85, 7)):
                s.put('bass', bass_sub(hz(root + step), length * s.beat), s.t(bar, beat))
    sw = dict(swing=0.22, unit=2)
    s.drum('kick', kit, 'kick', lambda b: 'x......x..x.....' if b % 4 != 3 else 'x......x..x...x.', groove, **sw)
    s.drum('snare', kit, 'snare', '....x.......x...', groove, **sw)
    s.drum('hats', kit, 'hat', lambda b: 'x.x.x.x.x.x.x.x.' if b % 2 else 'x.x.x.xox.x.x.xo', groove, p=0.25, **sw)
    s.drum('hats', kit, 'rim', lambda b: '..........x.....' if b % 2 else '', groove, gain=0.5, p=-0.3, **sw)
    melody = phrase(
        'A4 0 1.5, C5 1.5 .5, D5 2 1.5 | E5 0 1, D5 1 .5, B4 1.5 2 | G4 0 1, B4 1 1, D5 2 2 | C5 0 1.5, B4 1.5 .5, A4 2 1, G4 3 1'
        ' | A4 0 1.5, C5 1.5 .5, D5 2 1.5 | E5 0 1, D5 1 .5, B4 1.5 2 | G4 0 1, B4 1 1, D5 2 2 | E5 0 1.5, D5 1.5 .5, C5 2 2'
    )
    s.notes('lead', melody, lambda f, d: pluck(f, d, r, bright=0.45, decay=0.8), bar0=12)
    s.put('vinyl', vinyl(r, s.n), 0)
    intro = s.t(4)
    s.fx('keys', lambda x: sweep(x, 'lp', lambda sec: 500 * 8 ** min(1.0, sec / intro), q=0.9))
    s.fx('keys', lambda x: x + 0.25 * reverb(x, 1.8))
    s.fx('lead', lambda x: x + 0.35 * echo(x, s.beat * 0.75) + 0.3 * reverb(x, 2.2))
    s.fx('snare', lambda x: x + 0.2 * reverb(x, 1.2))
    for bus in ('kick', 'snare', 'hats'):
        s.fx(bus, lambda x: filt(x, 'lp', 7500, 1))
    return mix(s, dict(kick=-12, snare=-16, hats=-25, bass=-13, keys=-15, lead=-17, vinyl=-36)), dict(lp=11000, lufs=-15)


def t_boombap():
    s = Song(90, 20, seed=22)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 56, 3.0, 0.26, 0.45, 1.8), snare=lambda g: snare(g, 190, 0.17, 1.0, 0.6),
              hat=lambda g: hat(g, decay=0.035), ohat=lambda g: hat(g, open_=True, decay=0.18))
    prog = ['Am9', 'Fmaj7', 'Dm9', 'E7']
    groove = range(2, 18)
    for bar in range(20):
        name = prog[bar % 4]
        bus = 'keys_intro' if bar < 2 else 'keys'
        for beat, length in ((0, 1.25), (1.5, 0.5), (3, 0.75)):
            for m in chord(name, 62):
                s.put(bus, piano(hz(m), length * s.beat, 0.6 + 0.2 * r.random(), r), s.t(bar, beat) + r.normal(0, 0.003))
        if bar in groove:
            root = root_note(name, 55)
            for beat, length in ((0, 1.2), (1.75, 0.3), (2.5, 1.0)):
                s.put('bass', bass_sub(hz(root), length * s.beat, 1.6), s.t(bar, beat))
        if 10 <= bar < 18:
            pad = stack([hz(m) for m in chord(name, 67)], s.bar * 0.98, r, detune=8, attack=0.4, release=0.6, cutoff=2600, vibrato=0.003)
            s.put('pad', pad, s.t(bar))
    sw = dict(swing=0.2, unit=2)
    s.drum('kick', kit, 'kick', lambda b: 'x......x..x.....' if b % 4 != 3 else 'x......x..x..x..', groove, **sw)
    s.drum('snare', kit, 'snare', lambda b: '....x.......x...' if b % 8 != 7 else '....x.......x.oo', groove, **sw)
    s.drum('hats', kit, 'hat', 'x.x.x.x.x.x.x.x.', groove, p=0.2, **sw)
    s.drum('hats', kit, 'ohat', lambda b: '..............x.' if b % 2 else '', groove, gain=0.6, p=0.2, **sw)
    s.put('vinyl', vinyl(r, s.n, density=4), 0)
    s.fx('keys_intro', lambda x: filt(x, 'bp', 400, 2, fc2=2800))
    s.fx('keys', lambda x: x + 0.18 * reverb(x, 1.4))
    s.fx('pad', lambda x: x + 0.3 * reverb(x, 2.5))
    s.fx('snare', lambda x: x + 0.15 * reverb(x, 1.0))
    levels = dict(kick=-11, snare=-14, hats=-25, bass=-14, keys=-16, keys_intro=-17, pad=-22, vinyl=-36)
    return mix(s, levels), dict(lp=12000)


def t_trap():
    s = Song(140, 26, seed=33)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 58, 3.2, 0.16, 0.5, 2.0), clap=clap, snare=lambda g: snare(g, 200, 0.12, 1.0, 0.4),
              hat=lambda g: hat(g, decay=0.025), ohat=lambda g: hat(g, open_=True, decay=0.22))
    prog = ['Cm', 'Ab', 'Fm', 'G']
    drops = [b for b in range(26) if 4 <= b < 12 or 16 <= b < 24]
    kicks = ['x.....x...x.....', 'x.....x..x..x...', 'x.....x...x.....', 'x..x..x...x...x.']
    for bar in range(26):
        name = prog[bar % 4]
        s.put('pad', stack([hz(m) for m in chord(name, 60)], s.bar, r, detune=9, attack=0.3, release=0.5, cutoff=1100), s.t(bar))
        if 4 <= bar < 24:  # the 808 keeps going through the break
            root = root_note(name, 40)
            hits = [i for i, c in enumerate(kicks[bar % 4]) if c != '.']
            for j, i in enumerate(hits):
                end = hits[j + 1] if j + 1 < len(hits) else 16
                lift = bar % 4 == 3 and j == len(hits) - 1  # the last 808 of the G bar slides up an octave
                note = bass_808(hz(root + 12 * lift), (end - i) * s.bar / 16 * 0.95, hz(root) if lift else None)
                s.put('bass', note, s.t(bar) + i * s.bar / 16)
    s.drum('kick', kit, 'kick', lambda b: kicks[b % 4], drops)
    s.drum('snare', kit, 'clap', '........x.......', drops)
    s.drum('snare', kit, 'snare', '........x.......', drops, gain=0.6)
    s.drum('hats', kit, 'hat', lambda b: 'x.x.x.x.x.x.x.x.' if b % 2 == 0 else 'x.x.x.x.x.xtx.rr', drops, p=0.15)
    s.drum('hats', kit, 'ohat', lambda b: '..............x.' if b % 4 == 1 else '', drops, gain=0.5, p=-0.2)
    bells = phrase(
        'G5 0 .5, Eb5 .5 .5, C5 1 .5, D5 1.5 .5, Eb5 2 1, D5 3 .5, C5 3.5 .5 | C5 0 .5, Eb5 .5 .5, Ab5 1 1, G5 2 .5, Eb5 2.5 .5, C5 3 1'
        ' | F5 0 .5, Ab5 .5 .5, C6 1 1, Ab5 2 .5, G5 2.5 .5, F5 3 1 | G5 0 1, B5 1 .5, D6 1.5 .5, B5 2 1, G5 3 1'
    )
    for start in range(0, 24, 4):
        s.notes('lead', bells, lambda f, d: bell(f, d, 3.5, 1.6, 1.0), bar0=start)
    intro = s.t(4)
    s.fx('lead', lambda x: sweep(x, 'lp', lambda sec: 600 * 15 ** min(1.0, sec / intro)))
    s.fx('lead', lambda x: x + 0.3 * echo(x, s.beat * 0.75, 0.3) + 0.25 * reverb(x, 2.5))
    s.fx('pad', lambda x: x + 0.35 * reverb(x, 3.0))
    s.fx('snare', lambda x: x + 0.12 * reverb(x, 1.2))
    return mix(s, dict(kick=-12, bass=-11, snare=-14, hats=-23, lead=-16, pad=-23)), {}


def t_phonk():
    s = Song(130, 24, seed=44)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 55, 4.0, 0.22, 0.7, 2.6), clap=clap, snare=lambda g: snare(g, 210, 0.14, 1.2, 0.5),
              hat=lambda g: hat(g, decay=0.022), ohat=lambda g: hat(g, open_=True, decay=0.16))
    prog = ['F#m', 'F#m', 'D', 'E']
    riffs = [
        {0: 'F#5', 3: 'F#5', 6: 'A5', 8: 'C#6', 10: 'B5', 12: 'A5', 14: 'E5', 15: 'F#5'},
        {0: 'F#5', 3: 'F#5', 6: 'A5', 8: 'D6', 10: 'C#6', 12: 'B5', 13: 'A5', 14: 'F#5'},
        {0: 'D6', 3: 'D6', 6: 'C#6', 8: 'A5', 10: 'F#5', 12: 'A5', 14: 'B5'},
        {0: 'E6', 3: 'E6', 6: 'C#6', 8: 'B5', 10: 'G#5', 12: 'B5', 14: 'C#6', 15: 'E6'},
    ]
    drops = [b for b in range(24) if 4 <= b < 12 or 14 <= b < 22]
    pats = ['x.....x...x.....', 'x.....x...x...x.']
    for bar in range(24):
        for step, note in riffs[bar % 4].items():
            s.put('lead', cowbell(hz(note), 0.2), s.t(bar) + step * s.bar / 16, gain=1.0 if step % 4 == 0 else 0.8)
        if bar in drops:
            root = root_note(prog[bar % 4], 40)
            hits = [i for i, c in enumerate(pats[bar % 2]) if c != '.']
            for j, i in enumerate(hits):
                end = hits[j + 1] if j + 1 < len(hits) else 16
                s.put('bass', bass_808(hz(root), (end - i) * s.bar / 16 * 0.95, amount=4.0), s.t(bar) + i * s.bar / 16)
    s.drum('kick', kit, 'kick', lambda b: pats[b % 2], drops)
    s.drum('snare', kit, 'clap', '....x.......x...', drops)
    s.drum('snare', kit, 'snare', '....x.......x...', drops, gain=0.7)
    s.drum('hats', kit, 'hat', lambda b: 'xoxoxoxoxoxoxoxo' if b % 4 != 3 else 'xoxoxoxoxoxoxtrr', drops, p=0.2)
    s.drum('hats', kit, 'ohat', '..x...x...x...x.', drops, gain=0.45, p=-0.15)
    s.put('fx', riser(r, s.bar * 2), s.t(12))
    for b in (4, 14):
        s.put('fx', reverse_crash(r, s.beat * 2), s.t(b) - s.beat * 2)
        s.put('fx', crash(r), s.t(b))
    intro = s.t(4)
    s.fx('lead', lambda x: sweep(x, 'lp', lambda sec: 350 * 34 ** min(1.0, sec / intro), q=1.2))
    s.fx('lead', lambda x: 0.8 * drive(norm(x) * 1.5, 1.8) + 0.18 * reverb(norm(x), 1.5))
    s.fx('kick', lambda x: drive(norm(x), 1.6))
    return mix(s, dict(kick=-11, bass=-11, snare=-14, hats=-24, lead=-15, fx=-24)), {}


def t_house():
    s = Song(124, 28, seed=55)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 50, 4.0, 0.3, 0.35, 1.4), clap=clap, hat=lambda g: hat(g, decay=0.03),
              ohat=lambda g: hat(g, open_=True, decay=0.2), shaker=shaker)
    prog = ['Am9', 'Dm9', 'Fmaj9', 'Em7']
    s.drum('kick', kit, 'kick', 'x...x...x...x...', range(0, 26))
    s.drum('snare', kit, 'clap', '....x.......x...', range(8, 24))
    s.drum('hats', kit, 'hat', 'oxoxoxoxoxoxoxox', range(0, 28), gain=0.6, p=0.2)
    s.drum('hats', kit, 'ohat', '..x...x...x...x.', range(4, 26), gain=0.7, p=-0.1)
    s.drum('hats', kit, 'shaker', 'xoxxxoxxxoxxxoxx', range(16, 24), gain=0.5, p=0.35)
    for bar in range(28):
        name = prog[bar % 4]
        if 4 <= bar < 24:
            root = root_note(name, 45)
            for at in at_steps(s, bar, (2, 6, 10, 14)):
                s.put('bass', bass_pluck(hz(root), s.bar / 16 * 1.6, r), at)
        if 8 <= bar < 25:
            freqs = [hz(m) for m in chord(name, 64)]
            for at in at_steps(s, bar, (3, 6, 11) if bar % 2 == 0 else (3, 6, 10, 13)):
                stab = stack(freqs, s.bar / 16 * 1.5, r, voices=2, detune=6, attack=0.003, decay=0.12, sustain=0.35, release=0.12, cutoff=2600)
                s.put('keys', stab, at)
        if 16 <= bar < 24:
            s.put('pad', stack([hz(m) for m in chord(name, 60)], s.bar, r, detune=12, attack=0.5, release=0.8, cutoff=2000), s.t(bar))
    melody = phrase(
        'E5 0 .5, G5 .75 .5, A5 1.5 1, G5 3 .5, E5 3.5 .5 | D5 0 .5, F5 .75 .5, A5 1.5 1, C6 3 1'
        ' | C6 0 .5, A5 .75 .5, G5 1.5 1, E5 3 1 | B4 0 .5, D5 .75 .5, E5 1.5 1.5, G5 3.5 .5'
    )
    for start in (16, 20):
        s.notes('lead', melody, lambda f, d: pluck(f, d, r, bright=0.8, decay=0.5), bar0=start)
    kicks = s.times['kick']
    for bus, depth in (('bass', 0.75), ('keys', 0.5), ('pad', 0.6), ('lead', 0.3)):
        s.fx(bus, lambda x, d=depth: x * duck(s.n, kicks, d, 0.2))
    s.fx('keys', lambda x: x + 0.3 * reverb(x, 1.6))
    s.fx('pad', lambda x: x + 0.3 * reverb(x, 2.5))
    s.fx('lead', lambda x: x + 0.3 * echo(x, s.beat * 0.75, 0.35) + 0.2 * reverb(x, 2.0))
    s.fx('snare', lambda x: x + 0.15 * reverb(x, 1.2))
    return mix(s, dict(kick=-11, snare=-15, hats=-23, bass=-13, keys=-17, pad=-21, lead=-18)), {}


def t_edm():
    s = Song(128, 34, seed=66)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 52, 4.5, 0.28, 0.5, 1.8), clap=clap, snare=lambda g: snare(g, 220, 0.12, 1.0, 0.3),
              hat=lambda g: hat(g, decay=0.03), ohat=lambda g: hat(g, open_=True, decay=0.16))
    prog = ['Fm', 'Db', 'Ab', 'Eb']
    drops = [b for b in range(34) if 8 <= b < 16 or 24 <= b < 32]
    builds = [(4, 8), (20, 24)]
    for bar in range(34):
        name = prog[bar % 4]
        if bar not in drops:  # arpeggio and pad everywhere but the drops
            tones = chord(name, 72)
            seq = tones + [tones[1] + 12]
            for i, at in enumerate(at_steps(s, bar, range(16))):
                s.put('arp', synth_pluck(hz(seq[i % len(seq)]), s.bar / 16 * 0.9, r, 'saw', 3500, 700, 0.08), at)
            s.put('pad', stack([hz(m) for m in chord(name, 60)], s.bar, r, detune=12, attack=0.6, release=0.8, cutoff=1800), s.t(bar))
        else:
            chords = stack([hz(m) for m in chord(name, 64)], s.bar * 0.97, r, voices=7, detune=30, attack=0.01, release=0.2, cutoff=8000)
            s.put('chords', chords, s.t(bar))
            root = root_note(name, 40)
            for i in range(8):
                s.put('bass', bass_pluck(hz(root), s.beat * 0.45, r, bright=1200), s.t(bar, i * 0.5))
    lead = phrase(
        'C5 0 .5, C5 .75 .25, Ab4 1 .5, F4 1.5 .5, C5 2 .5, Eb5 2.5 .5, F5 3 1'
        ' | F5 0 .5, F5 .75 .25, Eb5 1 .5, Db5 1.5 .5, F5 2 .5, Ab5 2.5 .5, F5 3 1'
        ' | Eb5 0 .5, Eb5 .75 .25, C5 1 .5, Ab4 1.5 .5, C5 2 .5, Eb5 2.5 .5, Ab5 3 1'
        ' | G5 0 .5, G5 .75 .25, F5 1 .5, Eb5 1.5 .5, Bb4 2 .5, Eb5 2.5 .5, G5 3 1'
    )
    voice = dict(voices=5, detune=20, attack=0.005, decay=0.2, sustain=0.6, release=0.15, cutoff=7000)
    for start in (8, 12, 24, 28):
        s.notes('lead', lead, lambda f, d: stack([f, f * 2], d, r, **voice), bar0=start)
    s.drum('kick', kit, 'kick', 'x...x...x...x...', drops + [4, 5, 20, 21])
    s.drum('snare', kit, 'clap', '....x.......x...', drops)
    s.drum('hats', kit, 'ohat', '..x...x...x...x.', drops, gain=0.7, p=0.15)
    s.drum('hats', kit, 'hat', 'x.x.x.x.x.x.x.x.', drops, gain=0.5, p=-0.15)
    for a, b in builds:  # snare roll that speeds up, noise riser and a rising synth
        for k, pat in enumerate(('x...x...x...x...', 'x.x.x.x.x.x.x.x.', 'xxxxxxxxxxxxxxxx', 'rrrrrrrrrrrrrr..')):
            s.drum('snare', kit, 'snare', pat, [a + k], gain=0.35 + 0.2 * k)
        s.put('fx', riser(r, s.bar * 4 - s.beat * 0.5), s.t(a))
        s.put('fx', uplifter(s.bar * 2 - s.beat * 0.5), s.t(a + 2))
    for b in (8, 24):
        s.put('fx', impact(r), s.t(b))
        s.put('fx', crash(r), s.t(b))
    s.put('fx', impact(r), s.t(32))
    kicks = s.times['kick']
    for bus, depth in (('chords', 0.7), ('bass', 0.85), ('lead', 0.35), ('pad', 0.5)):
        s.fx(bus, lambda x, d=depth: x * duck(s.n, kicks, d, 0.22))

    def arp_cutoff(sec):  # closed in the intro, opening through each build
        for a, b in builds:
            if s.t(a) <= sec < s.t(b):
                return 1500 * (16000 / 1500) ** ((sec - s.t(a)) / (s.t(b) - s.t(a)))
        return 1500 if sec < s.t(4) else 2500 if s.t(16) <= sec < s.t(20) else 16000

    s.fx('arp', lambda x: sweep(x, 'lp', arp_cutoff))
    silence = np.ones(s.n)  # half a beat of silence right before each drop
    for b in (8, 24):
        silence[ns(s.t(b) - s.beat * 0.5) : ns(s.t(b))] = 0
    for bus in ('arp', 'pad'):
        s.fx(bus, lambda x: x * silence)
    s.fx('chords', lambda x: x + 0.2 * reverb(x, 2.0))
    s.fx('lead', lambda x: x + 0.25 * echo(x, s.beat * 0.75, 0.3) + 0.2 * reverb(x, 2.0))
    s.fx('pad', lambda x: x + 0.3 * reverb(x, 3.0))
    s.fx('arp', lambda x: x + 0.25 * echo(x, s.beat * 0.75, 0.4) + 0.2 * reverb(x, 2.0))
    return mix(s, dict(kick=-10, snare=-15, hats=-24, bass=-13, chords=-16, lead=-15, arp=-18, pad=-21, fx=-20)), {}


def t_cinematic():
    s = Song(100, 24, seed=77, tail=5)
    r = s.rng
    kit = Kit(r, taiko=taiko, tom=lambda g: tom(g, 95, 0.45), tomhi=lambda g: tom(g, 140, 0.35))
    prog, prog2 = ['Dm', 'Bb', 'F', 'C'], ['Dm', 'Bb', 'Gm', 'A']

    def chord_at(bar):
        return (prog2 if 16 <= bar < 20 else prog)[bar % 4]

    s.put('low', stack([hz('D1'), hz('D2')], s.t(24) - 0.5, r, voices=2, detune=6, attack=2.0, release=3.0, cutoff=260), 0)
    dm = [hz(m) for m in ('D2', 'A2', 'D3', 'F3')]
    for b, length in ((0, 1.8), (2, 1.8), (20, 3.0)):
        s.put('brass', braam(dm, s.bar * length, r), s.t(b))
    for bar in range(4, 20):
        name = chord_at(bar)
        r0 = root_note(name, 220)
        figure = (r0, r0 + 7, r0 + third(name), r0 + 7)
        for i, at in enumerate(at_steps(s, bar, range(16))):
            s.put('strings', spiccato(hz(figure[i % 4]), s.bar / 16 * 0.9, r), at, gain=1.0 if i % 4 == 0 else 0.75)
        low = root_note(name, 55)
        s.put('cellos', stack([hz(low), hz(low + 12)], s.bar, r, voices=2, detune=6, attack=0.25, release=0.5, cutoff=1400, vibrato=0.003), s.t(bar))
        if bar >= 12:
            s.put('pad', stack([hz(m) for m in chord(name, 67)], s.bar, r, detune=8, attack=0.4, release=0.8, cutoff=2600, vibrato=0.004), s.t(bar))
    melody = phrase(
        'A4 0 1.5, D5 1.5 .5, F5 2 2 | D5 0 1.5, C5 1.5 .5, Bb4 2 2 | C5 0 1.5, D5 1.5 .5, F5 2 2 | E5 0 2, G5 2 1, E5 3 1'
        ' | F5 0 1.5, E5 1.5 .5, D5 2 2 | D5 0 1.5, F5 1.5 .5, Bb5 2 2 | Bb5 0 1, A5 1 1, G5 2 2 | A5 0 2, C#6 2 1, E6 3 1'
    )
    s.notes('brass', melody, lambda f, d: brass(f, d, r), bar0=12)
    s.drum('drums', kit, 'taiko', 'X.......x.......', range(6, 12))
    s.drum('drums', kit, 'taiko', lambda b: 'X..x..x.X..x..x.' if b % 4 != 3 else 'X..x..x.X.xxXxXx', range(12, 20))
    s.drum('drums', kit, 'tomhi', 'x.x.x.x.........', [11])
    s.drum('drums', kit, 'tom', '........x.x.xxxx', [11])
    s.put('fx', reverse_crash(r, s.bar), s.t(12) - s.bar)
    s.put('fx', crash(r, 2.5), s.t(12))
    s.put('fx', impact(r, 2.5), s.t(12))
    s.put('fx', impact(r, 3.0), s.t(20))
    s.fx('strings', lambda x: x + 0.25 * reverb(x, 2.2))
    s.fx('brass', lambda x: x + 0.35 * reverb(x, 2.8))
    s.fx('drums', lambda x: x + 0.35 * reverb(x, 2.5))
    s.fx('pad', lambda x: x + 0.4 * reverb(x, 3.0))
    s.fx('cellos', lambda x: x + 0.25 * reverb(x, 2.5))
    return mix(s, dict(drums=-11, low=-17, strings=-16, cellos=-17, brass=-14, pad=-20, fx=-18)), dict(lufs=-15)


def t_synthwave():
    s = Song(110, 24, seed=88)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 52, 3.5, 0.3, 0.4, 1.5), gsnare=gated_snare, hat=lambda g: hat(g, decay=0.03),
              tom=lambda g: tom(g, 120, 0.4), tomlo=lambda g: tom(g, 85, 0.45))
    prog = ['Am', 'F', 'C', 'G']
    for bar in range(24):
        name = prog[bar % 4]
        tones = chord(name, 69)
        seq = [tones[0], tones[1], tones[2], tones[0] + 12]
        for i, at in enumerate(at_steps(s, bar, range(16))):
            s.put('arp', synth_pluck(hz(seq[i % 4]), s.bar / 16 * 0.8, r, 'pulse', 4000, 900, 0.07, width=0.3), at)
        s.put('pad', stack([hz(m) for m in chord(name, 60)], s.bar, r, detune=14, attack=0.5, release=0.8, cutoff=2400), s.t(bar))
        if 4 <= bar < 20:
            root = root_note(name, 45)
            for i in range(8):
                s.put('bass', bass_pluck(hz(root + 12 * (i % 2)), s.beat * 0.42, r, bright=1600), s.t(bar, i * 0.5))
    s.drum('kick', kit, 'kick', lambda b: 'x.......x.......' if b < 12 else 'x...x...x...x...', range(4, 20))
    s.drum('snare', kit, 'gsnare', '....x.......x...', range(4, 20))
    s.drum('hats', kit, 'hat', 'x.x.x.x.x.x.x.x.', range(4, 20), gain=0.7, p=0.2)
    s.drum('perc', kit, 'tom', '........x.x.....', [11, 19], p=-0.3)
    s.drum('perc', kit, 'tomlo', '............x.x.', [11, 19], p=0.3)
    melody = phrase('E5 0 1, A5 1 1, G5 2 .5, E5 2.5 1.5 | A5 0 1.5, G5 1.5 .5, F5 2 2 | E5 0 1, G5 1 1, C6 2 2 | B5 0 1.5, A5 1.5 .5, G5 2 1, D5 3 1')
    freq, amp = legato(s, shift(melody, 12) + shift(melody, 16), glide=0.04, vibrato=0.005)
    s.put('lead', lead_saw(freq, amp, r), 0)
    kicks = s.times['kick']
    s.fx('bass', lambda x: x * duck(s.n, kicks, 0.4, 0.18))
    s.fx('pad', lambda x: x * duck(s.n, kicks, 0.3, 0.25))
    s.fx('arp', lambda x: x + 0.3 * echo(x, s.beat * 0.75, 0.4) + 0.2 * reverb(x, 2.0))
    s.fx('lead', lambda x: x + 0.3 * echo(x, s.beat * 0.75, 0.35) + 0.3 * reverb(x, 2.5))
    s.fx('pad', lambda x: x + 0.3 * reverb(x, 3.0))
    s.fx('perc', lambda x: x + 0.3 * reverb(x, 1.5))
    return mix(s, dict(kick=-12, snare=-14, hats=-25, perc=-18, bass=-13, arp=-19, pad=-20, lead=-15)), {}


def t_pop():
    s = Song(120, 24, seed=99)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 54, 3.5, 0.26, 0.4, 1.5), clap=clap, snare=lambda g: snare(g, 210, 0.13, 0.9, 0.4),
              hat=lambda g: hat(g, decay=0.03), shaker=shaker)
    prog = ['C', 'G', 'Am', 'F']
    chorus = range(12, 20)
    for bar in range(24):
        name = prog[bar % 4]
        for beat in range(4):
            for m in chord(name, 64):
                vel = 0.55 + 0.15 * (beat == 0) + 0.1 * r.random()
                s.put('keys', piano(hz(m), s.beat * 0.9, vel, r), s.t(bar, beat) + r.normal(0, 0.003))
        if 4 <= bar < 20:
            root = root_note(name, 50)
            for i in range(8):
                s.put('bass', bass_pluck(hz(root), s.beat * 0.4, r, bright=1400), s.t(bar, i * 0.5))
        if bar in chorus:
            tones = chord(name, 76)
            for i in range(8):
                s.put('arp', pluck(hz(tones[i % len(tones)]), s.beat * 0.4, r, bright=0.9, decay=0.35), s.t(bar, i * 0.5), p=0.3)
    s.drum('kick', kit, 'kick', lambda b: 'x...x...x...x...' if b in chorus else 'x.......x.x.....', range(4, 20))
    s.drum('snare', kit, 'clap', '....x.......x...', range(4, 24))
    s.drum('snare', kit, 'snare', '....x.......x...', chorus, gain=0.6)
    s.drum('hats', kit, 'shaker', 'xoxoxoxoxoxoxoxo', range(0, 24), gain=0.6, p=0.3)
    s.drum('hats', kit, 'hat', '..x...x...x...x.', chorus, gain=0.6, p=-0.2)
    melody = phrase(
        'E5 0 .5, G5 .5 .5, C6 1 1, G5 2 1, E5 3 1 | D5 0 .5, G5 .5 .5, B5 1 1.5, A5 2.5 .5, G5 3 1'
        ' | C6 0 1, B5 1 .5, A5 1.5 .5, E5 2 2 | F5 0 1, A5 1 1, G5 2 2'
    )
    freq, amp = legato(s, shift(melody, 12) + shift(melody, 16), glide=0.03, vibrato=0.006, rate=5.8, attack=0.02)
    s.put('lead', whistle(freq, amp, r), 0)
    s.fx('keys', lambda x: x + 0.2 * reverb(x, 1.6))
    s.fx('lead', lambda x: x + 0.25 * echo(x, s.beat * 0.5, 0.3) + 0.25 * reverb(x, 2.0))
    s.fx('snare', lambda x: x + 0.2 * reverb(x, 1.4))
    s.fx('arp', lambda x: x + 0.2 * reverb(x, 1.6))
    return mix(s, dict(kick=-12, snare=-14, hats=-24, bass=-14, keys=-16, arp=-21, lead=-15)), {}


def t_dnb():
    s = Song(174, 42, seed=111)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 55, 3.5, 0.2, 0.5, 1.6), snare=lambda g: snare(g, 200, 0.15, 1.1, 0.6),
              hat=lambda g: hat(g, decay=0.025), ride=lambda g: hat(g, open_=True, decay=0.35, tone=0.8))
    prog = ['Em9', 'Cmaj7', 'Am9', 'Bm7']  # two bars per chord
    drops = [b for b in range(42) if 8 <= b < 24 or 32 <= b < 40]
    for bar in range(0, 42, 2):
        name = prog[(bar // 2) % 4]
        s.put('pad', stack([hz(m) for m in chord(name, 62)], s.bar * 2, r, detune=12, attack=0.6, release=1.0, cutoff=2200), s.t(bar))
        if bar in drops:
            root = root_note(name, 40)
            s.put('bass', reese(hz(root), s.bar * 1.3, r), s.t(bar))
            s.put('bass', reese(hz(root), s.bar * 0.6, r), s.t(bar + 1, 2))
    s.drum('kick', kit, 'kick', lambda b: 'x.........x.....' if b % 2 == 0 else 'x.........x...x.', drops)
    s.drum('snare', kit, 'snare', lambda b: '....x.......x...' if b % 4 != 3 else '....x..o....x.oo', drops)
    s.drum('hats', kit, 'hat', 'x.xox.xox.xox.xo', drops + list(range(4, 8)), gain=0.6, p=0.2)
    s.drum('hats', kit, 'ride', 'x...x...x...x...', range(24, 32), gain=0.4)
    melody = phrase(
        'B5 0 1.5, A5 1.5 .5, G5 2 2 | F#5 0 2, E5 2 2 | E5 0 1.5, G5 1.5 .5, B5 2 2 | C6 0 2, B5 2 2'
        ' | A5 0 1.5, C6 1.5 .5, B5 2 2 | G5 0 2, E5 2 2 | F#5 0 1.5, D5 1.5 .5, A5 2 2 | B5 0 4'
    )
    for start in (16, 32):
        s.notes('lead', melody, lambda f, d: bell(f, d, 2.0, 1.2, 1.4), bar0=start)
    for b in (8, 32):  # a riser into each drop
        s.put('fx', riser(r, s.bar * 4), s.t(b - 4))
        s.put('fx', impact(r), s.t(b))
        s.put('fx', crash(r), s.t(b))
    kicks = s.times['kick']
    s.fx('pad', lambda x: x * duck(s.n, kicks, 0.35, 0.15))
    s.fx('pad', lambda x: x + 0.35 * reverb(x, 3.0))
    s.fx('lead', lambda x: x + 0.3 * echo(x, s.beat * 0.75, 0.35) + 0.3 * reverb(x, 2.5))
    s.fx('snare', lambda x: x + 0.15 * reverb(x, 1.2))
    return mix(s, dict(kick=-12, snare=-13, hats=-23, bass=-12, pad=-19, lead=-18, fx=-21)), {}


def t_sad_piano():
    s = Song(70, 17, seed=122, tail=6)
    r = s.rng
    prog = ['Am', 'F', 'C', 'G', 'Am', 'Em', 'F', 'G']
    for bar in range(17):
        name = 'Am' if bar == 16 else prog[bar % 8]
        root, third_ = root_note(name, 82), third(name)
        if bar == 16:  # final chord
            for m in (root, root + 7, root + 12, root + 12 + third_):
                s.put('keys', piano(hz(m), s.bar * 1.5, 0.5, r), s.t(bar))
        else:  # left hand: a flowing arpeggio, each note held like with the sustain pedal
            for i, iv in enumerate((0, 7, 12, 12 + third_, 19, 12 + third_, 12, 7)):
                vel = 0.35 + 0.1 * (i == 0) + 0.05 * r.random()
                s.put('keys', piano(hz(root + iv), (8 - i) * 0.5 * s.beat, vel, r), s.t(bar, i * 0.5) + r.normal(0, 0.006))
        if bar >= 8:
            strings = stack([hz(m) for m in chord(name, 60)], s.bar * (1.5 if bar == 16 else 1.0), r, detune=8, attack=1.2,
                            release=2.5, cutoff=2200, vibrato=0.004)
            s.put('pad', strings, s.t(bar))
    melody = phrase(
        'E5 0 2, G5 2 1, E5 3 1 | D5 0 3, B4 3 1 | C5 0 1.5, B4 1.5 .5, A4 2 1, C5 3 1 | B4 0 2, G4 2 1, E4 3 1'
        ' | A4 0 1.5, C5 1.5 .5, F5 2 2 | E5 0 1, D5 1 1, B4 2 2 | E5 0 2, D5 2 1, C5 3 1 | C5 0 1.5, B4 1.5 .5, A4 2 2'
        ' | G4 0 1, C5 1 1, E5 2 2 | D5 0 2, B4 2 2 | A5 0 2, G5 2 1, E5 3 1 | G5 0 1.5, E5 1.5 .5, B4 2 2'
        ' | C5 0 1, F5 1 1, A5 2 2 | G5 0 2, D5 2 1, B4 3 1 | A4 0 4'
    )
    s.notes('melody', melody, lambda f, d: piano(f, d, 0.62, r), bar0=2)
    s.fx('keys', lambda x: x + 0.3 * reverb(x, 3.2))
    s.fx('melody', lambda x: x + 0.3 * reverb(x, 3.2))
    s.fx('pad', lambda x: x + 0.4 * reverb(x, 3.5))
    return mix(s, dict(keys=-15, melody=-13, pad=-21)), dict(lufs=-16)


def t_ambient():
    s = Song(60, 12, seed=133, tail=7)
    r = s.rng
    prog = ['Cmaj9', 'Fmaj7#11', 'Am9', 'Gsus2']  # two bars each
    for k in range(6):
        name = prog[k % 4]
        start, length = s.t(2 * k), s.bar * 2
        s.put('pad', stack([hz(m) for m in chord(name, 60)], length, r, detune=10, attack=2.5, decay=1.0, sustain=0.9, release=4.0, cutoff=1800), start)
        env = adsr(length, 2.0, 1.0, 0.9, 3.0)
        s.put('low', sine(hz(root_note(name, 40)), len(env)) * env, start)
    at = 1.0
    while at < s.t(12) - 1:
        tones = chord(prog[int(at // (s.bar * 2)) % 4], 84)
        note = tones[int(r.integers(len(tones)))]
        s.put('bells', bell(hz(note), 1.0, 2.0, 0.8, 2.5), at, p=r.uniform(-0.6, 0.6), gain=0.4 + 0.6 * r.random())
        at += float(r.choice([0.75, 1.0, 1.5, 2.0]))
    s.fx('pad', lambda x: sweep(x, 'lp', lambda sec: 900 + 1500 * (0.5 - 0.5 * np.cos(TAU * sec / (s.bar * 6)))))
    s.fx('pad', lambda x: x + 0.5 * reverb(x, 5.0))
    s.fx('bells', lambda x: x + 0.4 * echo(x, 0.75, 0.45) + 0.6 * reverb(x, 6.0))
    return mix(s, dict(pad=-15, low=-19, bells=-20)), dict(lufs=-17)


def t_desi():
    s = Song(100, 24, seed=144)
    r = s.rng
    kit = Kit(r, dagga=dhol_bass, tilli=dhol_stick, clap=clap)
    prog = ['D', 'C', 'G', 'D']
    riffs = [  # tumbi riff on a triplet grid (12 steps per bar)
        {0: 'A5', 2: 'A5', 3: 'D6', 5: 'C6', 6: 'A5', 8: 'G5', 9: 'A5', 11: 'F#5'},
        {0: 'G5', 2: 'G5', 3: 'C6', 5: 'A5', 6: 'G5', 8: 'E5', 9: 'G5', 11: 'E5'},
        {0: 'B5', 2: 'B5', 3: 'D6', 5: 'C6', 6: 'B5', 8: 'A5', 9: 'G5', 11: 'D5'},
        {0: 'A5', 2: 'A5', 3: 'D6', 5: 'C6', 6: 'A5', 8: 'F#5', 9: 'E5', 11: 'D5'},
    ]
    full = range(4, 20)
    for bar in range(23):
        name = prog[bar % 4]
        for step, note in riffs[bar % 4].items():
            s.put('lead', pluck(hz(note), s.bar / 12 * 0.9, r, bright=1.0, decay=0.25), s.t(bar) + step * s.bar / 12, p=0.2)
        if bar in full:
            s.put('keys', harmonium([hz(m) for m in chord(name, 62)], s.bar * 0.98, r), s.t(bar))
            root = root_note(name, 45)
            for step in (0, 6):
                s.put('bass', bass_sub(hz(root), 5 * s.bar / 12, 1.5), s.t(bar) + step * s.bar / 12)
    s.drum('perc', kit, 'dagga', 'X....xX....x', range(4, 23))
    s.drum('perc', kit, 'tilli', lambda b: '..xx.o..xx.o' if b >= 4 else '..x.....x...', range(0, 23), p=0.15)
    s.drum('snare', kit, 'clap', '...x.....x..', full)
    s.drum('perc', kit, 'dagga', 'X...........', [23])
    melody = phrase(
        'A5 0 1, B5 1 .5, A5 1.5 .5, F#5 2 1, A5 3 1 | G5 0 1.5, E5 1.5 .5, C6 2 1, G5 3 1'
        ' | D6 0 1, B5 1 1, A5 2 .5, G5 2.5 .5, B5 3 1 | A5 0 2, F#5 2 1, D5 3 1'
        ' | A5 0 1, B5 1 .5, A5 1.5 .5, F#5 2 1, A5 3 1 | G5 0 1.5, E5 1.5 .5, C6 2 1, G5 3 1'
        ' | D6 0 1, B5 1 1, A5 2 .5, G5 2.5 .5, B5 3 1 | A5 0 1, D6 1 3'
    )
    freq, amp = legato(s, shift(melody, 12), glide=0.07, vibrato=0.007, rate=5.5)
    s.put('flute', flute(freq, amp, r), 0)
    s.fx('lead', lambda x: x + 0.2 * echo(x, s.beat * 0.5, 0.25) + 0.15 * reverb(x, 1.5))
    s.fx('keys', lambda x: x + 0.25 * reverb(x, 2.0))
    s.fx('flute', lambda x: x + 0.35 * reverb(x, 2.5))
    s.fx('perc', lambda x: x + 0.12 * reverb(x, 1.2))
    return mix(s, dict(perc=-11, snare=-16, bass=-14, keys=-19, lead=-16, flute=-15)), {}


def t_devotional():
    s = Song(70, 17, seed=155, tail=5)
    r = s.rng
    plucks = {note: [tanpura(hz(note), 4.5, r) for _ in range(3)] for note in ('G#2', 'C#3', 'C#2')}
    for bar in range(17):  # tanpura: Pa, Sa, Sa, low Sa (Sa = C#)
        for beat, note in ((0, 'G#2'), (1, 'C#3'), (2, 'C#3'), (3, 'C#2')):
            s.put('drone', plucks[note][int(r.integers(3))], s.t(bar, beat), p=-0.3 + 0.2 * beat)
    s.put('pad', harmonium([hz('C#3'), hz('G#3'), hz('C#4')], s.t(17) - 0.5, r, attack=1.5), 0)
    for b in (0, 6, 16):
        s.put('bell', temple_bell(r), s.t(b), p=0.3)
    theka = ('dha', 'ge', 'na', 'ti', 'na', 'ka', 'dhi', 'na')  # keharwa, eight beats
    strokes = {bol: [tabla(r, bol) for _ in range(3)] for bol in dict.fromkeys(theka)}
    for bar in range(6, 16):
        for i, bol in enumerate(theka):
            hit = strokes[bol][int(r.integers(3))]
            s.put('perc', hit, s.t(bar, i * 0.5) + r.normal(0, 0.004), gain=1.0 if i in (0, 6) else 0.75)
    s.put('perc', tabla(r, 'dha'), s.t(16))
    melody = phrase(  # Raag Bhupali on bansuri: Sa Re Ga Pa Dha (C# D# F G# A#)
        'F5 0 2, D#5 2 1, C#5 3 1 | A#4 0 1, C#5 1 1, D#5 2 .5, F5 2.5 1.5 | G#5 0 2, F5 2 1, D#5 3 1 | F5 0 1.5, D#5 1.5 .5, C#5 2 2'
        ' | A#4 2 1, C#5 3 1 | C#5 0 .5, D#5 .5 .5, F5 1 1, G#5 2 1, F5 3 1 | D#5 0 1, F5 1 .5, D#5 1.5 .5, C#5 2 2'
        ' | G#5 0 .5, A#5 .5 .5, C#6 1 1, A#5 2 1, G#5 3 1 | F5 0 1, G#5 1 1, F5 2 .5, D#5 2.5 .5, C#5 3 1'
        ' | C#5 0 .5, D#5 .5 .5, F5 1 1, G#5 2 1, A#5 3 1 | C#6 0 2, A#5 2 1, G#5 3 1 | F5 0 1, G#5 1 .5, F5 1.5 .5, D#5 2 1, F5 3 1'
        ' | D#5 0 1, C#5 1 1, A#4 2 1, C#5 3 1 | F5 0 2, D#5 2 2 | C#5 0 4 | C#5 0 4'
    )
    freq, amp = legato(s, shift(melody, 1), glide=0.12, vibrato=0.008, rate=5.0, attack=0.08)
    s.put('flute', flute(freq, amp, r), 0)
    s.fx('drone', lambda x: x + 0.3 * reverb(x, 2.5))
    s.fx('flute', lambda x: x + 0.45 * reverb(x, 3.5))
    s.fx('bell', lambda x: x + 0.4 * reverb(x, 4.0))
    s.fx('perc', lambda x: x + 0.15 * reverb(x, 1.5))
    return mix(s, dict(drone=-17, pad=-24, bell=-18, perc=-14, flute=-13)), dict(lufs=-16)


def t_reggaeton():
    s = Song(95, 24, seed=166)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 55, 3.2, 0.25, 0.45, 1.6), snare=lambda g: snare(g, 230, 0.1, 0.9, 0.5), rim=rim,
              hat=lambda g: hat(g, decay=0.03))
    prog = ['Am', 'F', 'C', 'G']
    main = range(4, 20)
    dembow = '...x..x....x..x.'
    for bar in range(24):
        name = prog[bar % 4]
        freqs = [hz(m) for m in chord(name, 64)]
        for at in at_steps(s, bar, (0, 3, 6, 10, 12) if bar < 23 else (0,)):
            stab = stack(freqs, s.bar / 16 * 1.4, r, voices=2, detune=8, attack=0.003, decay=0.15, sustain=0.3, release=0.12, cutoff=3200)
            s.put('keys', stab, at)
        s.put('pad', stack([hz(m) for m in chord(name, 57)], s.bar, r, voices=2, detune=10, attack=0.3, release=0.5, cutoff=1500), s.t(bar))
        if bar in main:
            root = root_note(name, 40)
            for step, length in ((0, 3), (3, 3), (6, 2), (8, 3), (11, 3), (14, 2)):
                s.put('bass', bass_808(hz(root), length * s.bar / 16 * 0.95, amount=1.8), s.t(bar) + step * s.bar / 16)
    s.drum('kick', kit, 'kick', 'x...x...x...x...', main)
    s.drum('kick', kit, 'kick', 'x.......x.......', range(20, 23))
    s.drum('snare', kit, 'snare', dembow, main)
    s.drum('snare', kit, 'rim', dembow, range(0, 4), gain=0.7)
    s.drum('hats', kit, 'hat', 'x.x.x.x.x.x.x.x.', range(0, 23), gain=0.6, p=0.25)
    melody = phrase(
        'E5 0 .75, D5 .75 .75, C5 1.5 .5, A4 2 1, C5 3 .5, D5 3.5 .5 | C5 0 .75, A4 .75 .75, C5 1.5 .5, F5 2 1.5, E5 3.5 .5'
        ' | E5 0 .75, G5 .75 .75, E5 1.5 .5, C5 2 1, D5 3 1 | D5 0 .75, B4 .75 .75, G4 1.5 .5, B4 2 1, D5 3 1'
    )
    for start in (12, 16):
        s.notes('lead', melody, lambda f, d: pluck(f, d, r, bright=0.85, decay=0.45), bar0=start)
    s.fx('keys', lambda x: x + 0.2 * reverb(x, 1.5))
    s.fx('lead', lambda x: x + 0.3 * echo(x, s.beat * 0.75, 0.35) + 0.2 * reverb(x, 1.8))
    s.fx('pad', lambda x: x + 0.3 * reverb(x, 2.5))
    s.fx('snare', lambda x: x + 0.12 * reverb(x, 1.0))
    return mix(s, dict(kick=-12, snare=-15, hats=-25, bass=-12, keys=-17, pad=-23, lead=-15)), {}


def t_inspiring():
    s = Song(100, 24, seed=177, tail=4)
    r = s.rng
    kit = Kit(r, kick=lambda g: kick(g, 54, 3.0, 0.28, 0.3, 1.3), clap=clap, shaker=shaker)
    prog = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'F']
    for bar in range(24):
        name = 'C' if bar == 23 else prog[bar % 8]
        tones = chord(name, 67)
        low = root_note(name, 60)
        if bar == 23:  # final chord
            for m in tones + [low, low + 12]:
                s.put('keys', piano(hz(m), s.bar * 1.5, 0.55, r), s.t(bar))
        else:
            for i in range(8):  # right hand: chord pulses in eighths
                for m in tones:
                    vel = 0.42 + 0.12 * (i % 2 == 0) + 0.05 * r.random()
                    s.put('keys', piano(hz(m), s.beat * 0.45, vel, r), s.t(bar, i * 0.5))
            s.put('keys', piano(hz(low), s.bar * 0.95, 0.5, r), s.t(bar))
        if 4 <= bar < 20:
            root = root_note(name, 45)
            for beat in (0, 2):
                s.put('bass', bass_sub(hz(root), s.beat * 1.8), s.t(bar, beat))
            arp = chord(name, 76)
            for i in range(16):
                s.put('arp', pluck(hz(arp[i % len(arp)]), s.beat * 0.25, r, bright=0.75, decay=0.4), s.t(bar, i * 0.25), p=-0.3)
        if bar >= 12:
            length = s.bar * (1.5 if bar == 23 else 1.0)
            s.put('pad', stack([hz(m) for m in chord(name, 60)], length, r, detune=8, attack=0.5, release=1.5, cutoff=2600, vibrato=0.004), s.t(bar))
    s.drum('kick', kit, 'kick', 'x.......x.......', range(4, 12))
    s.drum('kick', kit, 'kick', 'x...x...x...x...', range(12, 20))
    s.drum('snare', kit, 'clap', '....x.......x...', range(12, 20))
    s.drum('hats', kit, 'shaker', 'xoxoxoxoxoxoxoxo', range(4, 20), gain=0.6, p=0.3)
    melody = phrase(
        'E5 0 1, G5 1 1, C6 2 1.5, B5 3.5 .5 | D6 0 1, B5 1 1, G5 2 2 | C6 0 1, A5 1 .5, G5 1.5 .5, F5 2 2 | A5 0 1, G5 1 1, A5 2 1, C6 3 1'
        ' | G5 0 1, C6 1 1, E6 2 2 | D6 0 1.5, C6 1.5 .5, B5 2 2 | A5 0 2, G5 2 2 | F5 0 4'
    )
    s.notes('lead', melody, lambda f, d: bell(f, d, 4.0, 0.6, 1.2), bar0=12)
    s.fx('keys', lambda x: x + 0.22 * reverb(x, 2.0))
    s.fx('arp', lambda x: x + 0.25 * echo(x, s.beat * 0.75, 0.3) + 0.2 * reverb(x, 2.0))
    s.fx('lead', lambda x: x + 0.25 * echo(x, s.beat * 0.75, 0.3) + 0.3 * reverb(x, 2.5))
    s.fx('pad', lambda x: x + 0.35 * reverb(x, 3.0))
    s.fx('snare', lambda x: x + 0.2 * reverb(x, 1.5))
    return mix(s, dict(kick=-13, snare=-16, hats=-25, bass=-15, keys=-15, arp=-21, pad=-20, lead=-16)), {}


# (id, folder, name, bpm, tags, function); the folder becomes a tag too
TRACKS = [
    ('lofi-chill', 'lofi', 'Lo-fi Chill', 85, ['chill', 'relaxed', 'study', 'jazzy'], t_lofi),
    ('boom-bap', 'hiphop', 'Boom Bap', 90, ['hip-hop', 'groovy', 'vinyl', 'piano'], t_boombap),
    ('trap-dark', 'trap', 'Dark Trap', 140, ['dark', 'hard', '808'], t_trap),
    ('phonk-drift', 'phonk', 'Phonk Drift', 130, ['aggressive', 'cowbell', 'car', '808'], t_phonk),
    ('house-groove', 'edm', 'House Groove', 124, ['house', 'dance', 'groovy'], t_house),
    ('edm-drop', 'edm', 'EDM Drop', 128, ['energetic', 'build-up', 'drop', 'festival'], t_edm),
    ('cinematic-epic', 'cinematic', 'Epic Cinematic', 100, ['epic', 'trailer', 'dramatic', 'orchestral'], t_cinematic),
    ('synthwave-night', 'synthwave', 'Synthwave Night', 110, ['retro', '80s', 'night', 'drive'], t_synthwave),
    ('pop-upbeat', 'pop', 'Upbeat Pop', 120, ['happy', 'bright', 'summer', 'vlog'], t_pop),
    ('dnb-rush', 'dnb', 'Drum & Bass Rush', 174, ['fast', 'energetic', 'liquid'], t_dnb),
    ('sad-piano', 'piano', 'Sad Piano', 70, ['sad', 'emotional', 'calm'], t_sad_piano),
    ('ambient-calm', 'ambient', 'Ambient Calm', None, ['calm', 'peaceful', 'meditation', 'background'], t_ambient),
    ('desi-dhol', 'desi', 'Desi Dhol', 100, ['bhangra', 'festive', 'indian', 'wedding'], t_desi),
    ('devotional-raag', 'devotional', 'Devotional Raag', 70, ['bhakti', 'indian', 'flute', 'tanpura', 'peaceful'], t_devotional),
    ('reggaeton-dembow', 'latin', 'Reggaeton Dembow', 95, ['reggaeton', 'dance', 'dembow'], t_reggaeton),
    ('inspiring-rise', 'corporate', 'Inspiring Rise', 100, ['motivational', 'uplifting', 'piano', 'vlog'], t_inspiring),
]


# ----------------------------------------------------------------------------------------------------------- output


def ebur128(ffmpeg, x=None, path=None):
    """(integrated loudness in LUFS, true peak in dBTP), measured by ffmpeg's EBU R128 meter on samples or a file."""
    src = ['-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', 'pipe:0'] if path is None else ['-i', str(path)]
    cmd = [ffmpeg, '-hide_banner', '-nostats', *src, '-af', 'ebur128=peak=true:framelog=verbose', '-f', 'null', '-']
    raw = None if x is None else np.ascontiguousarray(x.T, dtype='<f4').tobytes()
    log = subprocess.run(cmd, input=raw, capture_output=True, check=True).stderr.decode('utf8', 'replace')
    summary = log[log.rindex('Summary:') :]
    peak = re.search(r'Peak:\s+(-?[\d.]+|-inf)', summary).group(1)
    return float(re.search(r'I:\s+(-?[\d.]+) LUFS', summary).group(1)), float(peak)


def master(x, ffmpeg, lp=None, lufs=TARGET_LUFS, fade=2.5, ceiling=CEILING):
    """High-pass, optional low-pass, fade-out, then gain and true-peak limiting to `lufs` integrated loudness."""
    x = filt(x, 'hp', 30)
    if lp:
        x = filt(x, 'lp', lp, 1)
    x = filt(x, 'lp', 18000, 8)  # nothing worth keeping is up there, and it would only cause overshoots
    k = ns(fade)
    x[:, -k:] *= np.linspace(1, 0, k) ** 2
    x = x * (ceiling / truepeak(x).max())
    for _ in range(5):
        measured = ebur128(ffmpeg, x)[0]
        if abs(measured - lufs) < 0.2:
            break
        x = limiter(x * 10 ** ((lufs - measured) / 20), ceiling)
    return x


def save(x, path, ffmpeg, tags):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', 'pipe:0',
           '-c:a', 'libmp3lame', '-b:a', '192k', '-id3v2_version', '3']
    for key, value in tags.items():
        cmd += ['-metadata', f'{key}={value}']
    subprocess.run(cmd + [str(path)], input=np.ascontiguousarray(x.T, dtype='<f4').tobytes(), check=True)


def main():
    ap = argparse.ArgumentParser(description='Generate the music of this library (CC0).')
    ap.add_argument('--only', help='only tracks whose id contains this text')
    ap.add_argument('--out', default=str(ROOT / 'music'), help='output folder (default: music/)')
    ap.add_argument('--ffmpeg', default='ffmpeg', help='ffmpeg binary with libmp3lame')
    ap.add_argument('--list', action='store_true', help='list the tracks and exit')
    args = ap.parse_args()
    if args.list:
        for tid, folder, name, bpm, _, _ in TRACKS:
            print(f'{tid:18} {folder:11} {bpm or "-":>4}  {name}')
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {'license': 'CC0-1.0', 'author': 'ReelForge Library', 'source': SOURCE}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    done = 0
    for tid, folder, name, bpm, tags, fn in TRACKS:
        if args.only and args.only not in tid:
            continue
        print(f'{tid} ...', end=' ', flush=True)
        mixed, opts = fn()
        path = out / folder / (f'{tid}-{bpm}bpm.mp3' if bpm else f'{tid}.mp3')
        id3 = {'title': name, 'artist': 'ReelForge Library', 'genre': folder, 'comment': f'CC0-1.0, {SOURCE}'}
        ceiling = CEILING
        for _ in range(3):
            x = master(mixed, args.ffmpeg, ceiling=ceiling, **opts)
            save(x, path, args.ffmpeg, id3)
            lufs, peak = ebur128(args.ffmpeg, path=path)
            if peak <= MAX_PEAK:
                break
            ceiling *= 10 ** ((MAX_PEAK - 0.1 - peak) / 20)
        side = {'id': f'music-{tid}', 'name': name, 'tags': tags, **({'bpm': bpm} if bpm else {})}
        path.with_name(path.name + '.json').write_text(json.dumps(side, indent=2) + '\n')
        shown = path.relative_to(out.parent) if out.parent in path.parents else path
        print(f'{x.shape[1] / SR:.0f} s, {lufs:.1f} LUFS, {peak:.1f} dBTP -> {shown}')
        done += 1
    if not done:
        sys.exit('no track matched --only')


if __name__ == '__main__':
    main()
