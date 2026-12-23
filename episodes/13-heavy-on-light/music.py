"""Slow strings for the video, composed and synthesised here; low notes sink with the heavy fluid, high ones rise with the light one.
The notes follow the picture: one size takes over at 5 s, mushroom heads at 8 s, merging at 11 s, last moment held from 19.8 s.

  python music.py media/video.mp4 media/video_music.mp4        adds the sound, the picture is copied unchanged
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

FF = imageio_ffmpeg.get_ffmpeg_exe()
R, SEC = 48000, 21.6; N = int(R * SEC); LOUD = -21.                 # loudness of the finished track, LUFS
NAMES = dict(zip('C D E F G A B'.split(), (0, 2, 4, 5, 7, 9, 11)))


def hz(n): return 440 * 2 ** ((NAMES[n[0]] + ('#' in n) - ('b' in n) + 12 * (int(n[-1]) + 1) - 69) / 12)


def low(x, f, order=2): return sosfilt(butter(order, f, fs=R, output='sos'), x, axis=0)


def high(x, f, order=2): return sosfilt(butter(order, f, 'high', fs=R, output='sos'), x, axis=0)


BODY = dict(cello=((110, 60, 1.), (240, 90, .9), (480, 160, .65), (950, 380, .35), (2100, 900, .12)), violin=((290, 90, .9), (470, 130, 1.), (900, 300, .55), (1700, 600, .30), (2900, 900, .12)))


def bowed(n, dur, vel=.4, kind='cello', attack=1.1, release=1.6, players=5):
    """Section of bowed strings: saw-like partials through the body resonances, late vibrato, small differences between players."""
    f = hz(n); t = np.arange(int(dur * R)) / R; rng = np.random.default_rng(int(f * 3) + len(kind)); L = np.zeros((len(t), 2)); K = range(1, max(2, int(min(6500 / f, 26))) + 1)
    amp = [(sum(g * np.exp(-((f * k - c) / (1.6 * w)) ** 2) for c, w, g in BODY[kind]) + .10 / (1 + (f * k / 1500) ** 2)) / k ** .75 for k in K]; amp = np.array(amp) / np.linalg.norm(amp)
    for p in range(players):
        rate = rng.uniform(4.6, 5.6); depth = rng.uniform(5, 8) * np.clip((t - .7) / 1.4, 0, 1); drift = np.interp(t, np.linspace(0, dur, 9), rng.normal(0, 2.5, 9)); cents = rng.uniform(-6, 6) + depth * np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28)) + drift
        w = 2 * np.pi * np.cumsum(f * 2 ** (cents / 1200)) / R; v = sum(a * np.sin(k * w + rng.uniform(0, 6.28)) for k, a in zip(K, amp)); a = (rng.uniform(-.7, .7) + 1) * np.pi / 4; L += v[:, None] * np.array([np.cos(a), np.sin(a)]) / players
    return vel * L * (np.sin(np.pi / 2 * np.clip(t / attack, 0, 1)) ** 2 * np.sin(np.pi / 2 * np.clip((dur - t) / release, 0, 1)) ** 2)[:, None]


def lay(mix, x, t): i = int(t * R); x = x[:max(N - i, 0)]; mix[i:i + len(x)] += x


def room(x, wet=.35, T=2.8, dark=3200):
    """Reverberation: decaying noise, the treble dying first."""
    t = np.arange(int(1.6 * T * R)) / R; rng = np.random.default_rng(5); n = rng.normal(size=(len(t), 2)); h = low(n, dark) * np.exp(-6.9 * t / T)[:, None] + .5 * high(low(n, 7000), dark) * np.exp(-6.9 * t / (.45 * T))[:, None]
    h *= np.clip(t / .025, 0, 1)[:, None]; h = high(h, 160); h /= np.sqrt((h ** 2).sum(0)); w = np.stack([fftconvolve(x[:, c], h[:, c])[:N] for c in (0, 1)], 1); return (1 - .4 * wet) * x + wet * w


def strings():
    m = np.zeros((N, 2)); lowv = [(0, 5.8, 'D3', .30), (4.7, 4.2, 'B2', .36), (7.7, 4.2, 'G2', .42), (10.9, 4.2, 'E2', .46), (14.1, 4.2, 'A2', .40), (17.2, 4.4, 'D2', .40)]
    mid = [(2.2, 3.7, 'A3', .16), (4.7, 4.2, 'F#3', .20), (7.7, 4.2, 'D3', .22), (10.9, 4.2, 'B2', .24), (14.1, 4.2, 'E3', .22), (17.2, 4.4, 'A2', .22)]
    top = [(4.9, 4., 'D4', .15), (7.8, 2.5, 'F#4', .19), (9.5, 2.5, 'A4', .20), (11.1, 2.6, 'B4', .22), (12.9, 2.6, 'D5', .20), (14.6, 3.4, 'C#5', .17), (17.2, 4.4, 'F#4', .17)]
    for t, d, n, v in lowv + mid: lay(m, bowed(n, d, v, 'cello'), t)
    for t, d, n, v in top: lay(m, bowed(n, d, v, 'violin', 1., 1.3, 7), t)
    return room(low(m, 4600), .50, 3.4, 3000)


def loudness(wav):
    e = subprocess.run([FF, '-hide_banner', '-i', str(wav), '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr.split('Summary')[1]; g = lambda k: float(re.search(k + r':\s+(-?[\d.]+)', e).group(1)); return g('I'), g('LRA'), g('Peak')      # noqa: E731


def write(p, x): wavfile.write(p, R, np.round(np.clip(x, -1, 1) * 32767).astype(np.int16))


if __name__ == '__main__':
    x = high(strings(), 32); t = np.arange(N) / R; x *= (np.clip(t / .25, 0, 1) * np.sin(np.pi / 2 * np.clip((SEC - .03 - t) / 1.7, 0, 1)) ** 2)[:, None]; x *= .3 / np.abs(x).max()
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / 'strings.wav'; write(w, x); x *= 10 ** ((LOUD - loudness(w)[0]) / 20); x *= min(1, .7 / np.abs(x).max()); write(w, x)
        print('loudness %.1f LUFS, range %.1f, true peak %.1f dB' % loudness(w))
        subprocess.run([FF, '-y', '-v', 'error', '-i', sys.argv[1], '-i', str(w), '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', sys.argv[2]], check=True)
